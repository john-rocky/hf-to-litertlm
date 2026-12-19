// Stateful LSTMs require the Interpreter API. LiteRT 2.4.1 CompiledModel
// rejects variable tensors. Use the Android C interface as in Kokoro,
// or the exported C++ Interpreter from the Linux tflite-runtime wheel.
#pragma once
#ifdef __ANDROID__
extern "C" {
struct TfLiteModel;
struct TfLiteInterpreter;
struct TfLiteInterpreterOptions;
struct TfLiteTensor;
TfLiteModel* TfLiteModelCreateFromFile(const char*);
void TfLiteModelDelete(TfLiteModel*);
TfLiteInterpreter* TfLiteInterpreterCreate(const TfLiteModel*, const TfLiteInterpreterOptions*);
void TfLiteInterpreterDelete(TfLiteInterpreter*);
int TfLiteInterpreterAllocateTensors(TfLiteInterpreter*);
int TfLiteInterpreterResetVariableTensors(TfLiteInterpreter*);
int TfLiteInterpreterInvoke(TfLiteInterpreter*);
TfLiteTensor* TfLiteInterpreterGetInputTensor(const TfLiteInterpreter*, int);
const TfLiteTensor* TfLiteInterpreterGetOutputTensor(const TfLiteInterpreter*, int);
size_t TfLiteTensorByteSize(const TfLiteTensor*);
int TfLiteTensorCopyFromBuffer(TfLiteTensor*, const void*, size_t);
int TfLiteTensorCopyToBuffer(const TfLiteTensor*, void*, size_t);
}
#else
#include "tensorflow/lite/interpreter.h"
#include "tensorflow/lite/kernels/register.h"
#include "tensorflow/lite/model.h"
#endif

struct Segment {
  static void Require(bool ok) {
    if (!ok) throw std::runtime_error("Segmentation interpreter failed");
  }
#ifdef __ANDROID__
  TfLiteModel* model;
  TfLiteInterpreter* vm;
  explicit Segment(const char* path) {
    model = TfLiteModelCreateFromFile(path);
    Require(model);
    vm = TfLiteInterpreterCreate(model, nullptr);
    Require(vm && !TfLiteInterpreterAllocateTensors(vm));
  }
  ~Segment() {
    TfLiteInterpreterDelete(vm);
    TfLiteModelDelete(model);
  }
  size_t Samples() { return TfLiteTensorByteSize(TfLiteInterpreterGetInputTensor(vm, 0))/4; }
  void Run(const Floats& in, Floats& out) {
    Require(!TfLiteInterpreterResetVariableTensors(vm));
    Require(!TfLiteTensorCopyFromBuffer(TfLiteInterpreterGetInputTensor(vm, 0), in.data(), in.size()*4));
    Require(!TfLiteInterpreterInvoke(vm));
    auto* tensor = TfLiteInterpreterGetOutputTensor(vm, 0);
    out.resize(TfLiteTensorByteSize(tensor)/4);
    Require(!TfLiteTensorCopyToBuffer(tensor, out.data(), out.size()*4));
  }
#else
  std::unique_ptr<tflite::FlatBufferModel> model;
  std::unique_ptr<tflite::Interpreter> vm;
  explicit Segment(const char* path) {
    model = tflite::FlatBufferModel::BuildFromFile(path);
    Require(bool(model));
    tflite::ops::builtin::BuiltinOpResolver resolver;
    Require(tflite::InterpreterBuilder(*model, resolver)(&vm) == kTfLiteOk);
    Require(vm->AllocateTensors() == kTfLiteOk);
  }
  size_t Samples() { return vm->input_tensor(0)->bytes/4; }
  void Run(const Floats& in, Floats& out) {
    Require(vm->ResetVariableTensors() == kTfLiteOk);
    std::copy(in.begin(), in.end(), vm->typed_input_tensor<float>(0));
    Require(vm->Invoke() == kTfLiteOk);
    const auto* data = vm->typed_output_tensor<float>(0);
    out.assign(data, data + vm->output_tensor(0)->bytes/4);
  }
#endif
};
