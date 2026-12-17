// Run the same portable PCM frontend as the Android runner on the CPU check host.
#include "phone/asr_features.h"

int main(int argc, char** argv) try {
    static Tables tables;
    for (int i = 1; i < argc; ++i) {
        string file = argv[i];
        auto mel = features(read_pcm(file), tables);
        ofstream out(file + ".mel", ios::binary);
        out.write(reinterpret_cast<const char*>(mel.data()), mel.size() * sizeof(float));
        out.close();
        check(bool(out), "feature write failed");
    }
    return 0;
} catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
}
