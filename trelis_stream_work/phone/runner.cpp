// Offline PCM front end and stateful fixed-signature streaming decoder.
#include "runtime.h"
static constexpr int START=151669, END=151670, EOS=151645, EOT=151643;
static constexpr float MASK_VALUE=-30000.0f;
using Ids=vector<int>;
struct Result {
    Ids tokens;
    vector<Ids> decisions;
    int evictions=0, dropped=0, positions=0;
};

struct Chain {
    Runtime rt;
    Model encoder,embedding,head,blocks[7];
    Vec audio_kv, kv[7], start, end;
    size_t checked_steps=0;
    const Tables& tables;
    deque<int> lengths;
    int pos=0;
    Result result;
    Chain(const Tables& t, int threads):rt(threads),tables(t) {
        encoder.load(rt,"audio.tflite");
        embedding.load(rt,"embed.tflite");
        head.load(rt,"head.tflite");
        for (int b=0;b<7;b++) blocks[b].load(rt,"block"+to_string(b)+".tflite");
    }
    Vec embed(const int32_t* p,int n) {
        int32_t ids[8]={};
        auto& lookup=embedding.sigs.at("embed");
        copy_n(p,n,ids);
        auto& x=lookup.call({{ids,8}})[0];
        return Vec(x.begin(),x.begin()+2048*n);
    }
    const Vec& audio(const float* mel,int chunk) {
        Vec mask(102);
        fill_n(mask.begin(),max(0,96-6*chunk),MASK_VALUE);
        auto& y=encoder.sigs.at("encode").call({{mel,128*48},audio_kv,mask});
        for (int i=0;i<48*16;i++) {
            float* row=audio_kv.data()+i*96*64;
            memmove(row,row+6*64,90*64*sizeof(float));
            copy_n(y[1].data()+i*6*64,6*64,row+90*64);
        }
        return y[0];
    }
    const float* step(const Vec& input) {
        const int p=size(prompt), n=int(input.size()/2048);
        check(n==1 || n==8,"invalid step width");
        if (pos>=p) {
            if (n==8) lengths.push_back(0);
            if (pos+n>128) {
                check(lengths.size()>1,"cannot evict active chunk");
                int drop=lengths.front();
                lengths.pop_front();
                pos-=drop;
                // Keep the entire prompt. Do not rotate surviving keys again.
                for (auto& bank:kv) for (int r=0;r<64;r++) {
                    float* row=bank.data()+(r*128+p)*128;
                    memmove(row,row+drop*128,(pos-p)*128*sizeof(float));
                }
                result.dropped+=drop;
                ++result.evictions;
            }
            lengths.back()+=n;
        }
        check(pos+n<=128,"cache overflow");
        Vec mask(n*(128+n)), c(n*128), s(n*128);
        for (int i=0;i<n;i++) {
            float* row=mask.data()+i*(128+n);
            fill(row+pos,row+128,MASK_VALUE);
            fill(row+129+i,row+128+n,MASK_VALUE);
        }
        tables.rope(result.dropped+pos,n,c,s);
        const Vec* x=&input;
        for (int b=0;b<7;b++) {
            auto& y=blocks[b].sigs.at(n==8?"prefill":"decode").call({*x,kv[b],mask,c,s});
            for (int i=0;i<64;i++)
                copy_n(y[1].data()+i*n*128,n*128,kv[b].data()+(i*128+pos)*128);
            x=&y[0];
        }
        ++checked_steps;
        pos+=n;
        return x->data()+(n-1)*2048;
    }
    Result generate(const Vec& mel) {
        result={}; lengths.clear(); checked_steps=0;
        audio_kv.assign(48*16*96*64,0);
        // Eviction never overwrites the immutable prompt prefix. Reuse only
        // those 19 positions and the two constant boundary embeddings.
        const int p=size(prompt);
        if (start.empty()) {
            pos=0;
            for (auto& bank:kv) bank.assign(64*128*128,0);
            while (pos<p) {
                int n=pos+8<=p?8:1;
                step(embed(prompt+pos,n));
            }
            start=embed(&START,1);
            end=embed(&END,1);
        } else {
            pos=p;
            for (auto& bank:kv) for (int r=0;r<64;r++)
                fill_n(bank.data()+(r*128+p)*128,(128-p)*128,0.f);
        }
        for (size_t k=0;k<mel.size()/6144;k++) {
            const auto& a=audio(mel.data()+k*6144,k);
            Vec x=start;
            x.insert(x.end(),a.begin(),a.end());
            x.insert(x.end(),end.begin(),end.end());
            result.decisions.emplace_back();
            int t=-1;
            for (int j=0;j<32;j++) {
                auto& logits=head.sigs.at("head").call({{step(x),2048}})[0];
                t=max_element(logits.begin(),logits.end())-logits.begin();
                result.decisions.back().push_back(t);
                if (t==START || t==EOS || t==EOT) break;
                check(j<31,"32 token cap reached");
                result.tokens.push_back(t);
                x=embed(&t,1);
            }
            if (t==EOS || t==EOT) break;
        }
        result.positions=pos+result.dropped;
        check(size_t(result.positions)==size(prompt)+8*result.decisions.size()+result.tokens.size(),"position mismatch");
        return std::move(result);
    }
};

vector<string> load_tokens() {
    ifstream f("tokens.bin",ios::binary);
    vector<string> v(151936);
    for (auto& item:v) {
        uint16_t n=0;
        f.read(reinterpret_cast<char*>(&n),2);
        item.resize(n);
        check(bool(f.read(item.data(),n)),"truncated vocabulary");
    }
    check(f.peek()==EOF,"trailing vocabulary bytes");
    return v;
}

// ByteLevel pieces may split UTF-8. Replace malformed subsequences after joining.
string utf8(const string& s) {
    string out;
    for (size_t i=0;i<s.size();) {
        size_t start=i;
        unsigned char c=s[i++];
        if (c<128) {out+=c; continue;}
        int more=c<194 || c>244?-1:c<224?1:c<240?2:3;
        int lo=c==224?160:c==240?144:128, hi=c==237?159:c==244?143:191;
        while (more>0 && i<s.size()) {
            unsigned char b=s[i];
            if (b<lo || b>hi) break;
            i++; more--; lo=128; hi=191;
        }
        if (more==0) out.append(s,start,i-start);
        else out+="\xef\xbf\xbd";
    }
    return out;
}
string quote(const string& s) {
    ostringstream o; o<<'"';
    for (unsigned char c:s) {
        if (c=='"' || c=='\\') o<<'\\'<<c;
        else if (c<32) o<<"\\u"<<hex<<setw(4)<<setfill('0')<<int(c);
        else o<<c;
    }
    return o.str()+'"';
}
void ids(const Ids& v) {
    cout<<"[";
    for (size_t i=0;i<v.size();i++) cout<<(i?",":"")<<v[i];
    cout<<"]";
}
double seconds(Clock::time_point t) { return chrono::duration<double>(Clock::now()-t).count(); }
int main(int argc,char** argv) try {
    string mode=argc>1?argv[1]:"";
    if (argc<3 || mode!="cpu4") {
        cerr<<"usage: runner cpu4 file.pcm [...]\n";
        return 1;
    }
    int threads=4;
    cerr<<"mode="<<mode<<" attention_mask="<<MASK_VALUE<<endl;
    auto init=Clock::now();
    static Tables tables;
    auto vocab=load_tokens();
    Chain chain(tables,threads);
    cerr<<"setup_s="<<seconds(init)<<endl;
    for (int i=2;i<argc;i++) {
        string file=argv[i], id=file.substr(file.find_last_of('/')+1);
        if (id.size()>4 && id.substr(id.size()-4)==".pcm") id.resize(id.size()-4);
        cerr<<"transcribing "<<file<<endl;
        auto t=Clock::now();
        auto pcm=read_pcm(file);
        auto f=Clock::now();
        auto mel=features(pcm,tables);
        double feature_s=seconds(f);
        auto r=chain.generate(mel);
        string bytes;
        for (int token:r.tokens) bytes+=vocab.at(token);
        auto transcript=utf8(bytes);
        double wall=seconds(t);
        cerr<<id<<" finite_decoder_calls="<<chain.checked_steps*7<<" wall_s="<<wall<<endl;
        cout<<setprecision(12)<<"{\"mode\":"<<quote(mode)<<",\"cpu_threads\":"<<threads<<",\"id\":"<<quote(id)<<",\"samples\":"<<pcm.size()
            <<",\"wall_s\":"<<wall<<",\"feature_s\":"<<feature_s
            <<",\"transcript\":"<<quote(transcript)<<",\"tokens\":";
        ids(r.tokens);
        cout<<",\"decisions\":[";
        for (size_t j=0;j<r.decisions.size();j++) {
            if (j) cout<<",";
            ids(r.decisions[j]);
        }
        cout<<"],\"positions\":"<<r.positions<<",\"evictions\":"<<r.evictions
            <<",\"dropped_positions\":"<<r.dropped<<"}"<<endl;
        check(bool(cout),"write failed");
    }
    return 0;
} catch (const exception& e) { cerr<<"ERROR "<<e.what()<<endl;return 1; }
