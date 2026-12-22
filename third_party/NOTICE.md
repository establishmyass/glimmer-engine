# Included material

- The generated strings in [template_literals.h](../serve/template_literals.h) come from the [Muse Glimmer 1.5 chat template](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/blob/a40eef960bfbb0afd41ced4ba1fc168f46d968bf/chat_template.jinja) by Meta Superintelligence Labs. See the [Apache 2.0 license](glimmer/LICENSE) and [regeneration script](../tools/template_literals.py). The weight files and their usage policies live in the downloaded snapshots.
- [Marked](../web/vendor/marked-license.txt), [DOMPurify](../web/vendor/purify-license.txt), [Prism](../web/vendor/prism/license.txt) and [KaTeX](../web/vendor/katex/license.txt) handle Markdown, sanitizing, syntax highlighting and math in the browser. The executable includes these local files and their notices.
- The browser uses [Outfit](../web/fonts/OFL.txt) under the SIL Open Font License.
- [The JSON utility](../engine/json.h) adapts the local qwen4-engine and nemochonk-engine implementations.

The program links against the system CUDA runtime, NVML, PCRE2, llhttp, FFmpeg libraries and optionally libedit. The local examples and tests may use other tools as described in the [validation notes](../docs/validation.md).
