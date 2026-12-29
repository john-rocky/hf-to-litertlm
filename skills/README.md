# Agent skills

Each skill is a `SKILL.md` playbook that a coding agent can follow cold, from the files of this repository and the Hugging Face Hub.

* [`android-device-gate/`](android-device-gate/SKILL.md) — Run a converted LiteRT graph on a shared Android phone with `tools/devicebench`, after a fake-phone dry run on the Mac, and keep the record of every leg: the app's report, a verdict, the phone's clocks, temperatures and memory.
* [`faster-tflite/`](faster-tflite/SKILL.md) — Make a finished `.tflite` file faster or smaller, or repair its answers on a GPU, with `tools/faster_tflite` and without converting the model again, and bring the new file into the app: real inputs, the check of the answers, the choice of a form by length in Python and Kotlin, and the test on the device.
