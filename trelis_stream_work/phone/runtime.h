#pragma once
#include "asr_features.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "prompt.h"

void status(LiteRtStatus rc, const char* fn) {
    if (rc != kLiteRtStatusOk) throw runtime_error(string(fn)+" LiteRT status "+to_string(rc));
}
#define RT(f) status((f),#f)

struct Runtime {
    LiteRtEnvironment env = nullptr;
    LiteRtOptions opts = nullptr;
    explicit Runtime(int threads) {
        LiteRtEnvOption reg{};
        reg.tag = kLiteRtEnvOptionTagAutoRegisterAccelerators;
        reg.value.type = kLiteRtAnyTypeInt;
        reg.value.int_value = kLiteRtHwAcceleratorCpu;
        RT(LiteRtCreateEnvironment(1,&reg,&env));
        RT(LiteRtCreateOptions(&opts));
        RT(LiteRtSetOptionsHardwareAccelerators(opts,kLiteRtHwAcceleratorCpu));
        LiteRtOpaqueOptions cpu;
        // LiteRT 2.4.1 serialized options. Log the value used in the payload.
        string config="kernel_mode = \"delegate\"\nnum_threads = "+to_string(threads)+"\n";
        RT(LiteRtCreateOpaqueOptions("cpu_options",strdup(config.c_str()),free,&cpu));
        RT(LiteRtAddOpaqueOptions(opts,cpu));
        cerr<<"CPU XNNPACK num_threads="<<threads<<endl;
    }
    ~Runtime() { LiteRtDestroyOptions(opts); LiteRtDestroyEnvironment(env); }
};

struct Binding {
    string label;
    LiteRtCompiledModel cm;
    size_t index;
    vector<LiteRtTensorBuffer> in, out;
    vector<size_t> counts;
    vector<Vec> values;
    ~Binding() {
        for (auto b:in) LiteRtDestroyTensorBuffer(b);
        for (auto b:out) LiteRtDestroyTensorBuffer(b);
    }
    void bind(Runtime& rt, LiteRtSignature sig, bool input, bool embed) {
        size_t n;
        RT((input?LiteRtGetNumSignatureInputs:LiteRtGetNumSignatureOutputs)(sig,&n));
        for (size_t i=0;i<n;++i) {
            const char* name;
            LiteRtTensor t;
            LiteRtRankedTensorType type;
            LiteRtTensorBufferRequirements req;
            RT((input?LiteRtGetSignatureInputName:LiteRtGetSignatureOutputName)(sig,i,&name));
            check(name==string(input?"args_":"output_")+to_string(i),"unexpected tensor name");
            RT((input?LiteRtGetSignatureInputTensor:LiteRtGetSignatureOutputTensor)(sig,name,&t));
            RT(LiteRtGetRankedTensorType(t,&type));
            check(type.element_type==(input && embed?kLiteRtElementTypeInt32:kLiteRtElementTypeFloat32),"wrong dtype");
            RT((input?LiteRtGetCompiledModelInputBufferRequirements:LiteRtGetCompiledModelOutputBufferRequirements)(cm,index,i,&req));
            LiteRtTensorBuffer b;
            RT(LiteRtCreateManagedTensorBufferFromRequirements(rt.env,&type,req,&b));
            (input?in:out).push_back(b);
            size_t packed,allocated;
            RT(LiteRtGetTensorBufferPackedSize(b,&packed));
            RT(LiteRtGetTensorBufferSize(b,&allocated));
            check(packed && packed%4==0 && allocated>=packed,"bad tensor buffer");
            if (input) counts.push_back(packed/4);
            else values.emplace_back(packed/4);
        }
    }
    struct Input {
        const void* p;
        size_t n;
        Input(const Vec& v):p(v.data()),n(v.size()) {}
        Input(const void* p,size_t n):p(p),n(n) {}
    };
    const vector<Vec>& call(initializer_list<Input> args) {
        check(args.size()==in.size(),"wrong input count");
        size_t i=0;
        for (auto a:args) {
            check(a.n==counts[i],"wrong input length");
            void* ptr;
            RT(LiteRtLockTensorBuffer(in[i],&ptr,kLiteRtTensorBufferLockModeWrite));
            memcpy(ptr,a.p,a.n*4);
            RT(LiteRtUnlockTensorBuffer(in[i]));
            ++i;
        }
        RT(LiteRtRunCompiledModel(cm,index,in.size(),in.data(),out.size(),out.data()));
        for (i=0;i<out.size();++i) {
            void* ptr;
            RT(LiteRtLockTensorBuffer(out[i],&ptr,kLiteRtTensorBufferLockModeRead));
            memcpy(values[i].data(),ptr,values[i].size()*4);
            RT(LiteRtUnlockTensorBuffer(out[i]));
            for (float x:values[i]) if (!isfinite(x)) throw runtime_error(label+" non-finite output "+to_string(i));
        }
        return values;
    }
};

struct Model {
    LiteRtModel model = nullptr;
    LiteRtCompiledModel cm = nullptr;
    map<string,Binding> sigs;
    ~Model() {
        sigs.clear();
        if (cm) LiteRtDestroyCompiledModel(cm);
        if (model) LiteRtDestroyModel(model);
    }
    void load(Runtime& rt, string file) {
        RT(LiteRtCreateModelFromFile(rt.env,file.c_str(),&model));
        RT(LiteRtCreateCompiledModel(rt.env,model,rt.opts,&cm));
        size_t n;
        RT(LiteRtGetNumModelSignatures(model,&n));
        for (size_t i=0;i<n;i++) {
            LiteRtSignature sig;
            const char* key;
            RT(LiteRtGetModelSignature(model,i,&sig));
            RT(LiteRtGetSignatureKey(sig,&key));
            auto& s=sigs[key];
            s.label=file+" "+key;
            s.index=i; s.cm=cm;
            s.bind(rt,sig,true,file=="embed.tflite");
            s.bind(rt,sig,false,false);
            size_t w=string(key)=="decode"?1:8;
            vector<size_t> shape = {2048*w,8192*w};
            if (string(key)=="head") shape={151936};
            if (string(key)=="embed") shape.assign(1,8*2048);
            if (string(key)=="encode") shape={6*2048,48*16*6*64};
            check(s.values.size()==shape.size(),"unexpected outputs");
            for (size_t j=0;j<shape.size();j++) check(s.values[j].size()==shape[j],"output size mismatch");
        }
    }
};
