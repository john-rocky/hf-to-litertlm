#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;
using Vec = vector<float>;
void check(bool ok, const string& why) {
    if (!ok) throw runtime_error(why);
}
struct Tables {
    float window[400], filters[128][201], freq[64], cosine[4096][64], sine[4096][64];
    Tables() {
        ifstream s("tables.bin",ios::binary);
        check(bool(s.read(reinterpret_cast<char*>(this),sizeof(*this))) && s.peek()==EOF,"invalid tables.bin");
    }
    void rope(int start,int width,Vec& c,Vec& s) const {
        for (int r=0;r<width;r++) for (int j=0;j<64;j++) {
            int p=start+r, i=r*128+j;
            c[i]=c[i+64]=p<4096?cosine[p][j]:cosf(p*freq[j]);
            s[i]=s[i+64]=p<4096?sine[p][j]:sinf(p*freq[j]);
        }
    }
};

// Mixed radix 400 = 2^4 * 5^2. Forward DFT, no normalization.
struct Spectrum {
    using C=complex<double>;
    C roots[400];
    Spectrum() {
        for (int i=0;i<400;i++) roots[i]=C(polar(1.,-2*acos(-1.)*i/400));
    }
    void fft(const float* x,int stride,int n,C* y) const {
        if (n==1) { *y=*x; return; }
        int radix=n%2?5:2, m=n/radix;
        for (int j=0;j<radix;j++) fft(x+j*stride,stride*radix,m,y+j*m);
        for (int i=0;i<m;i++) {
            C v[5];
            for (int j=0;j<radix;j++) v[j]=y[i+j*m];
            for (int k=i;k<n;k+=m) {
                C sum=v[0];
                for (int j=1;j<radix;j++) sum+=v[j]*roots[(k*j*stride)%400];
                y[k]=sum;
            }
        }
    }
};

Vec log_mel(Vec& signal,const float* window,const float* filters) {
    const size_t frames=signal.size()/160;
    Spectrum fft;
    Vec mel(frames*128);
    for (size_t f=0;f<frames;f++) {
        float x[400],power[201];
        Spectrum::C y[400];
        for (int i=0;i<400;i++) {
            // Centered STFT. Reflect at sample zero, right edge is already silent.
            size_t p=abs(int64_t(f)*160+i-200);
            x[i]=(p<signal.size()?signal[p]:0.f)*window[i];
        }
        fft.fft(x,1,400,y);
        for (int k=0;k<=200;k++) {
            power[k]=norm(y[k]);
        }
        for (int j=0;j<128;j++) {
            float energy=0;
            for (int k=0;k<=200;k++) {
                energy+=power[k]*filters[j*201+k];
            }
            mel[j*frames+f]=log10f(max(energy,1.e-10f));
        }
    }
    return mel;
}

Vec features(const vector<int16_t>& pcm,const Tables& t) {
    const size_t chunks=(pcm.size()+7679)/7680+2, frames=chunks*48;
    Vec signal(chunks*7680);
    for (size_t i=0;i<pcm.size();i++) signal[i]=pcm[i]/32768.f;
    Vec db=log_mel(signal,t.window,&t.filters[0][0]);
    check(db.size()==128*frames,"invalid feature dimensions");
    float floor_db=*max_element(db.begin(),db.end())-8.f;
    Vec mel(db.size());
    for (size_t f=0;f<frames;f++) for (int j=0;j<128;j++)
        mel[((f/48)*128+j)*48+f%48]=(max(db[j*frames+f],floor_db)+4.f)/4.f;
    return mel;
}

vector<int16_t> read_pcm(const string& file) {
    ifstream f(file,ios::binary|ios::ate);
    auto n=streamoff(f.tellg());
    check(n>0 && n%2==0,"expected nonempty s16le PCM in "+file);
    vector<int16_t> pcm(n/2);
    f.seekg(0);
    check(bool(f.read(reinterpret_cast<char*>(pcm.data()),n)),"PCM read failed");
    return pcm;
}
