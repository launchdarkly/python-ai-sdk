# Changelog

## [1.2.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-1.2.0...launchdarkly-ai-langchain-agents-1.2.1) (2026-12-23)


### Bug Fixes

* **langchain-agents:** alias only the tools offered to Bedrock Nova ([#372](https://github.com/launchdarkly/python-ai-sdk/issues/372)) ([8e06dd1](https://github.com/launchdarkly/python-ai-sdk/commit/8e06dd13828f10bf7fac668680ee2ec12a237b10))

## [1.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-1.1.0...launchdarkly-ai-langchain-agents-1.2.0) (2026-12-22)


### Features

* **code-defined:** resolve code-defined prompts and agents against AI Configs ([#348](https://github.com/launchdarkly/python-ai-sdk/issues/348)) ([7fe9545](https://github.com/launchdarkly/python-ai-sdk/commit/7fe9545cb4c7a94749d509e1f29f6a646c8160f9))


### Bug Fixes

* **code-defined:** raise the ai-server floor to 1.4.0 ([#367](https://github.com/launchdarkly/python-ai-sdk/issues/367)) ([d4e0c67](https://github.com/launchdarkly/python-ai-sdk/commit/d4e0c6783db978b402f2383ad66ffbb86d4b18dd))
* **langchain-agents:** alias hyphenated tool names for Amazon Nova ([#347](https://github.com/launchdarkly/python-ai-sdk/issues/347)) ([11f3f0e](https://github.com/launchdarkly/python-ai-sdk/commit/11f3f0e1dc8bfc3a33de58a9efa20170ce9811fd))

## [1.1.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-1.0.3...launchdarkly-ai-langchain-agents-1.1.0) (2026-12-17)


### Features

* **client:** report cancelled calls and the tokens a failed call spent ([#352](https://github.com/launchdarkly/python-ai-sdk/issues/352)) ([0289a92](https://github.com/launchdarkly/python-ai-sdk/commit/0289a9214425f5e287bd39ebd8cec7b29a1e5a1f))
* **langchain:** route Gemini configs to ChatGoogleGenerativeAI ([#320](https://github.com/launchdarkly/python-ai-sdk/issues/320)) ([6a10959](https://github.com/launchdarkly/python-ai-sdk/commit/6a109593b91a7f806f31382605d5352de96808da))
* report cache tokens in offline eval generation event usage ([#355](https://github.com/launchdarkly/python-ai-sdk/issues/355)) ([5f65f22](https://github.com/launchdarkly/python-ai-sdk/commit/5f65f2222a42563bb036f78b56bbc55c2ef05813))


### Bug Fixes

* **ai:** raise the ai-server floor, document opencode timeout and failure tracking ([#353](https://github.com/launchdarkly/python-ai-sdk/issues/353)) ([e1ca18e](https://github.com/launchdarkly/python-ai-sdk/commit/e1ca18efe061b7f1ed199d383ff1833c5c994769))
* **client:** write tool span payloads as compact UTF-8 JSON ([#317](https://github.com/launchdarkly/python-ai-sdk/issues/317)) ([d9a40a4](https://github.com/launchdarkly/python-ai-sdk/commit/d9a40a4fa8f916adb5f6bdc1bf49ec955de20a3c))
* mark failed tool spans with error.type tool_error ([#319](https://github.com/launchdarkly/python-ai-sdk/issues/319)) ([ae10821](https://github.com/launchdarkly/python-ai-sdk/commit/ae108218d2ec7c1fa68b23e08a38173735076f09))
* track each native graph node under its own run id ([#345](https://github.com/launchdarkly/python-ai-sdk/issues/345)) ([b37b7f2](https://github.com/launchdarkly/python-ai-sdk/commit/b37b7f2def5937d6d95334aaa54f716b02f955d7))

## [1.0.3](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-1.0.2...launchdarkly-ai-langchain-agents-1.0.3) (2026-12-07)


### Bug Fixes

* classify prompt_cache_options and support langchain-openai 1.8.5 ([#325](https://github.com/launchdarkly/python-ai-sdk/issues/325)) ([2724c5c](https://github.com/launchdarkly/python-ai-sdk/commit/2724c5c0fe87cc0a3b3ab9cb2712a7d9883a6134))
* **langchain-agents:** build graph node models from the node's provider ([#321](https://github.com/launchdarkly/python-ai-sdk/issues/321)) ([118daea](https://github.com/launchdarkly/python-ai-sdk/commit/118daea513720e357456426c4c1c45d9fa0f2c94))
* **langchain:** classify new ChatAnthropic keys and require langchain-anthropic 1.7.9 ([#315](https://github.com/launchdarkly/python-ai-sdk/issues/315)) ([90f422a](https://github.com/launchdarkly/python-ai-sdk/commit/90f422ae8c69574a1fd92200dcb87af81a3f9eb7))


### Documentation

* fix the reconcile version and document dropped model parameters ([#332](https://github.com/launchdarkly/python-ai-sdk/issues/332)) ([2873c85](https://github.com/launchdarkly/python-ai-sdk/commit/2873c8542bbf4cadedecf91fcd3a31d91b6ccdce))

## [1.0.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-1.0.1...launchdarkly-ai-langchain-agents-1.0.2) (2026-11-24)


### Bug Fixes

* **langchain:** write aws.bedrock as the Bedrock provider name ([#297](https://github.com/launchdarkly/python-ai-sdk/issues/297)) ([f5a9852](https://github.com/launchdarkly/python-ai-sdk/commit/f5a98523ec0c44a5231e8d896e2d6b08039ddc9c))

## [1.0.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-1.0.0...launchdarkly-ai-langchain-agents-1.0.1) (2026-11-12)


### Bug Fixes

* **langchain-agents:** resolve the Bedrock model id through the shared prefix helper ([#285](https://github.com/launchdarkly/python-ai-sdk/issues/285)) ([ecb5192](https://github.com/launchdarkly/python-ai-sdk/commit/ecb5192ac66a351112c0d7e9a8e30e5238c9ba9d))
* **tools:** hand each handler only the tools its config attaches ([#279](https://github.com/launchdarkly/python-ai-sdk/issues/279)) ([4c786ef](https://github.com/launchdarkly/python-ai-sdk/commit/4c786eff17bbf48720b2fcdc35c0ae13871cfcb1))

## [1.0.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-0.3.0...launchdarkly-ai-langchain-agents-1.0.0) (2026-10-30)


### ⚠ BREAKING CHANGES

* **evaluations:** route generation and judges to a scoped wildcard handler only for its named providers, and accept two scoped wildcards of one mode when their lists differ
* **AIC-3439:** let wildcard handlers accept only named providers
* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218))
* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234))
* **client:** capture conversation content by default ([#213](https://github.com/launchdarkly/python-ai-sdk/issues/213))

### Features

* **AIC-3439:** let wildcard handlers accept only named providers ([454a4de](https://github.com/launchdarkly/python-ai-sdk/commit/454a4debec8e8d9b3d71f6affe070a7a8e446ddc))
* **client:** add result variant and value to the feature_flag span event ([#240](https://github.com/launchdarkly/python-ai-sdk/issues/240)) ([040d487](https://github.com/launchdarkly/python-ai-sdk/commit/040d487b49f159ddf3ab1a7dcc44d2b74baa7197))
* **client:** capture conversation content by default ([#213](https://github.com/launchdarkly/python-ai-sdk/issues/213)) ([77a7cf5](https://github.com/launchdarkly/python-ai-sdk/commit/77a7cf5a88be6dbfff66ea94e0e99780b2cd03df))
* **evaluations:** route generation and judges to a scoped wildcard handler only for its named providers, and accept two scoped wildcards of one mode when their lists differ ([454a4de](https://github.com/launchdarkly/python-ai-sdk/commit/454a4debec8e8d9b3d71f6affe070a7a8e446ddc))


### Bug Fixes

* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234)) ([88e57e6](https://github.com/launchdarkly/python-ai-sdk/commit/88e57e627d0b01b6fe89961e75d9efe08a3d9fdb))
* **AIC-3573:** never send a NativeTool to the model as a function tool ([#248](https://github.com/launchdarkly/python-ai-sdk/issues/248)) ([73caeae](https://github.com/launchdarkly/python-ai-sdk/commit/73caeae69c1eda516e3ae3e144878f2b517e5f61))
* **AIC-3590:** build Python langchain-agents with langchain.agents.create_agent ([#175](https://github.com/launchdarkly/python-ai-sdk/issues/175)) ([8218626](https://github.com/launchdarkly/python-ai-sdk/commit/82186262e24ef39af5c8a5b7fcf0cb5dcf9188f2))
* **AIC-3592:** make native LangGraph hand-offs complete ([#246](https://github.com/launchdarkly/python-ai-sdk/issues/246)) ([bfb738f](https://github.com/launchdarkly/python-ai-sdk/commit/bfb738f01f8e32852d0836db7edc486af1f1498b))
* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218)) ([5860b40](https://github.com/launchdarkly/python-ai-sdk/commit/5860b40078f69febc522680ec76519c25274a606))

## [0.3.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-0.2.6...launchdarkly-ai-langchain-agents-0.3.0) (2026-10-27)


### ⚠ BREAKING CHANGES

* handlers now forward the AI Config's model parameters to the provider, limited to each handler's list in TESTING.md 1.12. Configs that set parameters which used to be ignored now take effect.

### Bug Fixes

* pass AI Config model parameters through to every provider handler ([#107](https://github.com/launchdarkly/python-ai-sdk/issues/107)) ([e3afb3f](https://github.com/launchdarkly/python-ai-sdk/commit/e3afb3f2c19ebf7085f84e94cd5a53f2bbe929ae))

## [0.2.6](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-0.2.5...launchdarkly-ai-langchain-agents-0.2.6) (2026-10-23)


### Features

* **client:** add configure for SDK defaults ([#158](https://github.com/launchdarkly/python-ai-sdk/issues/158)) ([3736767](https://github.com/launchdarkly/python-ai-sdk/commit/373676797cd810c04548a7c0da32b8ea5f7c02c2))
* **langchain:** emit AG-UI text and tool events ([#163](https://github.com/launchdarkly/python-ai-sdk/issues/163)) ([ab5e9e1](https://github.com/launchdarkly/python-ai-sdk/commit/ab5e9e172fd33d26a15c26e84a75b01df31ea54c))


### Bug Fixes

* **AIC-3577:** send object tool results to the model as JSON ([#188](https://github.com/launchdarkly/python-ai-sdk/issues/188)) ([dead4bd](https://github.com/launchdarkly/python-ai-sdk/commit/dead4bdce43a1e68416a148073058da81030ab73))
* give native graph spans their LaunchDarkly identity ([#121](https://github.com/launchdarkly/python-ai-sdk/issues/121)) ([e863b6d](https://github.com/launchdarkly/python-ai-sdk/commit/e863b6d140bcc52ef058e1df374d40116bbaf762))

## [0.2.5](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-0.2.4...launchdarkly-ai-langchain-agents-0.2.5) (2026-10-09)


### Features

* **AIC-3495:** record which public helpers an application calls ([#145](https://github.com/launchdarkly/python-ai-sdk/issues/145)) ([19d2c2b](https://github.com/launchdarkly/python-ai-sdk/commit/19d2c2baf35440af57ed57f12f0413e524de27fa))


### Bug Fixes

* **agents:** accept sync tool handlers on invoke and native graphs ([#134](https://github.com/launchdarkly/python-ai-sdk/issues/134)) ([4ab5020](https://github.com/launchdarkly/python-ai-sdk/commit/4ab5020a0d8da04e18b0e230f86e2e13271bb9f9))
* **AIC-3506:** strip tools from LangChain model constructor kwargs ([#133](https://github.com/launchdarkly/python-ai-sdk/issues/133)) ([77c4979](https://github.com/launchdarkly/python-ai-sdk/commit/77c497966e58235ce18257a56fd6e6b139d2cf85))

## [0.2.4](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-0.2.3...launchdarkly-ai-langchain-agents-0.2.4) (2026-09-30)


### Features

* **AIC-3211:** record each graph node as its own tracking event ([#114](https://github.com/launchdarkly/python-ai-sdk/issues/114)) ([c3c439e](https://github.com/launchdarkly/python-ai-sdk/commit/c3c439ede989ea98c43d238b80467351c5920c56))

## [0.2.3](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-0.2.2...launchdarkly-ai-langchain-agents-0.2.3) (2026-09-21)


### Features

* **AIC-3106:** add multimodal history support to graph().invoke() ([#26](https://github.com/launchdarkly/python-ai-sdk/issues/26)) ([c91132d](https://github.com/launchdarkly/python-ai-sdk/commit/c91132de81f846326457c6d397be609b7a510e35))


### Bug Fixes

* **AIC-3382:** support Bedrock configs in LangChain handlers ([#101](https://github.com/launchdarkly/python-ai-sdk/issues/101)) ([04a67c7](https://github.com/launchdarkly/python-ai-sdk/commit/04a67c71bf8d21c7ef49a1283044ac1c5d77d219))
* apply Claude thinking parameters from the evaluated LangChain config ([#99](https://github.com/launchdarkly/python-ai-sdk/issues/99)) ([8be2318](https://github.com/launchdarkly/python-ai-sdk/commit/8be231801575e1071c50aab8e2d7b6a1c20fc16c))
* extract LangChain content-block text and apply model parameters after eval ([#80](https://github.com/launchdarkly/python-ai-sdk/issues/80)) ([a4e1aad](https://github.com/launchdarkly/python-ai-sdk/commit/a4e1aade8adea9f9dcf18c38b374d2de089a7cc1))


### Documentation

* replace stale launchdarkly-ai package name with launchdarkly-ai-python ([#40](https://github.com/launchdarkly/python-ai-sdk/issues/40)) ([3256db7](https://github.com/launchdarkly/python-ai-sdk/commit/3256db77a8f3e54c08635ea3a8157e60e5aa0f8b))

## [0.2.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-0.2.1...launchdarkly-ai-langchain-agents-0.2.2) (2026-09-08)


### Bug Fixes

* document docs link in package docstrings ([#76](https://github.com/launchdarkly/python-ai-sdk/issues/76)) ([b75366d](https://github.com/launchdarkly/python-ai-sdk/commit/b75366df3a740753d45995f93d649d46e1ddf6b7))

## [0.2.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-0.2.0...launchdarkly-ai-langchain-agents-0.2.1) (2026-09-08)


### Bug Fixes

* pin hatchling build backend to a metadata-compatible range ([#73](https://github.com/launchdarkly/python-ai-sdk/issues/73)) ([1f293a6](https://github.com/launchdarkly/python-ai-sdk/commit/1f293a60a772de1f7c7b3f05caba0c0b22c5591e))

## [0.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-0.1.4...launchdarkly-ai-langchain-agents-0.2.0) (2026-09-08)


### ⚠ BREAKING CHANGES

* **langchain-agents:** the span this handler emits is renamed from `langchain.agent` and `langchain.agent.stream` to `invoke_agent`. Queries selecting on the old names will not match. Prompt and completion content is no longer on spans unless the caller passes capture_content=True. gen_ai.system changes value; see below.

### Features

* emit $ld:ai:sdk:info event per AI package ([#62](https://github.com/launchdarkly/python-ai-sdk/issues/62)) ([65136a3](https://github.com/launchdarkly/python-ai-sdk/commit/65136a3aa07d1245b28c38a7f38946a3c75a4516))
* gate the judge explanation on capture_content ([8a66365](https://github.com/launchdarkly/python-ai-sdk/commit/8a66365059386b637d43c96c56b659867decb047))
* **langchain-agents:** emit invoke_agent, chat and execute_tool spans ([7683c9d](https://github.com/launchdarkly/python-ai-sdk/commit/7683c9df9cae4f9f4a7f2a5cdb0b3af07d322721))
* record judge scores as gen_ai.evaluation.result ([#43](https://github.com/launchdarkly/python-ai-sdk/issues/43)) ([7c8b0c9](https://github.com/launchdarkly/python-ai-sdk/commit/7c8b0c9820655c4a909366ad05d20c78050c4d17))


### Bug Fixes

* **langchain-agents:** a callback that raises must not leave a span unreachable ([2169a05](https://github.com/launchdarkly/python-ai-sdk/commit/2169a05147511bc72e0f1ab81fa9f6fbeb65ad2a))
* **langchain-agents:** a reported zero token count is not a missing one ([0d5e38c](https://github.com/launchdarkly/python-ai-sdk/commit/0d5e38c1d4ed44dbca0e2729d72314e6e4483647))
* **langchain-agents:** an abandoned stream marks its open spans, it does not fail them ([d087d73](https://github.com/launchdarkly/python-ai-sdk/commit/d087d737382b6dd3660aa0a32ff36bb5a5be57f5))
* **langchain-agents:** forward capture_content from the convenience wrapper ([06b210d](https://github.com/launchdarkly/python-ai-sdk/commit/06b210d0bab68e72b2734ea07c2a980af8b8c5e8))
* **langchain-agents:** keep a turn's billed tokens when its content write fails ([485db67](https://github.com/launchdarkly/python-ai-sdk/commit/485db678ed9769a2f9750f0e2736040e15167218))
* **langchain-agents:** keep the spans of a cancelled run ([ff53cc6](https://github.com/launchdarkly/python-ai-sdk/commit/ff53cc6d22c103ca524734839e7470ee5c6ee874))
* **langchain-agents:** make a successful run's total agree with its own spans ([6333808](https://github.com/launchdarkly/python-ai-sdk/commit/6333808dea92c312643deceef2cabbf0a18d1c45))
* **langchain-agents:** put the input content write inside the guard too ([0fa4ed1](https://github.com/launchdarkly/python-ai-sdk/commit/0fa4ed1c1a827315aa7f554cfea9279afde5d27c))
* **langchain-agents:** record the root completion the way the chat span does ([1f4242b](https://github.com/launchdarkly/python-ai-sdk/commit/1f4242bf6baed11349466f4bce7df30e997d6558))
* **langchain-agents:** report a cancelled stream as cancelled, not abandoned ([010a9ca](https://github.com/launchdarkly/python-ai-sdk/commit/010a9ca3f760b9cd8ed708a4e8be3e4a5142a7e5))
* **langchain-agents:** total the streaming root from the callbacks when the messages report nothing ([6ff5a94](https://github.com/launchdarkly/python-ai-sdk/commit/6ff5a94586b889d205794abda60d44a646b5967f))
* **langchain-agents:** track the chat span before writing content that can raise ([883da7b](https://github.com/launchdarkly/python-ai-sdk/commit/883da7b6ba09faf279a06d9e5d047b4cc8ec83a4))


### Documentation

* describe the span tree the SDK now emits ([bc7815a](https://github.com/launchdarkly/python-ai-sdk/commit/bc7815a61e46c96df9cd786b20bfceb7d8b13334))
* describe the span tree the SDK now emits ([#37](https://github.com/launchdarkly/python-ai-sdk/issues/37)) ([6a82ef5](https://github.com/launchdarkly/python-ai-sdk/commit/6a82ef5d1fdbae2b1228f9325d960979bcf50881))

## [0.1.4](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-0.1.3...launchdarkly-ai-langchain-agents-0.1.4) (2026-08-07)


### Bug Fixes

* update module docstrings across all packages ([1c53ea3](https://github.com/launchdarkly/python-ai-sdk/commit/1c53ea3c248c5d3b4f5a553ae71d9a6fa9144bcc))
* update module docstrings across all packages ([#24](https://github.com/launchdarkly/python-ai-sdk/issues/24)) ([3b5f82b](https://github.com/launchdarkly/python-ai-sdk/commit/3b5f82b7b65eee735fee5a49d28c8bd6a7feb3dc))

## [0.1.3](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-0.1.2...launchdarkly-ai-langchain-agents-0.1.3) (2026-08-07)


### Bug Fixes

* add missing contents:read permission to release jobs ([b33d50f](https://github.com/launchdarkly/python-ai-sdk/commit/b33d50f2d6726b88d6515c9e9d334ae11cb5e159))
* add missing contents:read permission to release jobs ([#21](https://github.com/launchdarkly/python-ai-sdk/issues/21)) ([da72e1a](https://github.com/launchdarkly/python-ai-sdk/commit/da72e1a079b02a14e62d615b53cb08e2b44e7ba8))

## [0.1.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-langchain-agents-0.1.1...launchdarkly-ai-langchain-agents-0.1.2) (2026-08-07)


### Features

* initial commit — LaunchDarkly AI SDK for Python ([0c74677](https://github.com/launchdarkly/python-ai-sdk/commit/0c7467797a86b3346631c1289941df0f6ac6595b))
* initial commit — LaunchDarkly AI SDK for Python ([#1](https://github.com/launchdarkly/python-ai-sdk/issues/1)) ([1cfbf42](https://github.com/launchdarkly/python-ai-sdk/commit/1cfbf4259aa3e75f4c30a0594636b889626eb6a6))

## 0.1.0 (2026-07-31)


### Features

* initial commit — LaunchDarkly AI SDK for Python ([0c74677](https://github.com/launchdarkly/python-ai-sdk/commit/0c7467797a86b3346631c1289941df0f6ac6595b))
* initial commit — LaunchDarkly AI SDK for Python ([#1](https://github.com/launchdarkly/python-ai-sdk/issues/1)) ([1cfbf42](https://github.com/launchdarkly/python-ai-sdk/commit/1cfbf4259aa3e75f4c30a0594636b889626eb6a6))

## Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
