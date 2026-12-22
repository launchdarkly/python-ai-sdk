# Changelog

## [1.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-1.1.0...launchdarkly-ai-openai-agents-1.2.0) (2026-12-22)


### Features

* **code-defined:** resolve code-defined prompts and agents against AI Configs ([#348](https://github.com/launchdarkly/python-ai-sdk/issues/348)) ([7fe9545](https://github.com/launchdarkly/python-ai-sdk/commit/7fe9545cb4c7a94749d509e1f29f6a646c8160f9))


### Bug Fixes

* **code-defined:** raise the ai-server floor to 1.4.0 ([#367](https://github.com/launchdarkly/python-ai-sdk/issues/367)) ([d4e0c67](https://github.com/launchdarkly/python-ai-sdk/commit/d4e0c6783db978b402f2383ad66ffbb86d4b18dd))

## [1.1.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-1.0.2...launchdarkly-ai-openai-agents-1.1.0) (2026-12-17)


### Features

* **client:** report cancelled calls and the tokens a failed call spent ([#352](https://github.com/launchdarkly/python-ai-sdk/issues/352)) ([0289a92](https://github.com/launchdarkly/python-ai-sdk/commit/0289a9214425f5e287bd39ebd8cec7b29a1e5a1f))
* report cache tokens in offline eval generation event usage ([#355](https://github.com/launchdarkly/python-ai-sdk/issues/355)) ([5f65f22](https://github.com/launchdarkly/python-ai-sdk/commit/5f65f2222a42563bb036f78b56bbc55c2ef05813))


### Bug Fixes

* **ai:** raise the ai-server floor, document opencode timeout and failure tracking ([#353](https://github.com/launchdarkly/python-ai-sdk/issues/353)) ([e1ca18e](https://github.com/launchdarkly/python-ai-sdk/commit/e1ca18efe061b7f1ed199d383ff1833c5c994769))
* **client:** write tool span payloads as compact UTF-8 JSON ([#317](https://github.com/launchdarkly/python-ai-sdk/issues/317)) ([d9a40a4](https://github.com/launchdarkly/python-ai-sdk/commit/d9a40a4fa8f916adb5f6bdc1bf49ec955de20a3c))
* mark failed tool spans with error.type tool_error ([#319](https://github.com/launchdarkly/python-ai-sdk/issues/319)) ([ae10821](https://github.com/launchdarkly/python-ai-sdk/commit/ae108218d2ec7c1fa68b23e08a38173735076f09))
* track each native graph node under its own run id ([#345](https://github.com/launchdarkly/python-ai-sdk/issues/345)) ([b37b7f2](https://github.com/launchdarkly/python-ai-sdk/commit/b37b7f2def5937d6d95334aaa54f716b02f955d7))

## [1.0.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-1.0.1...launchdarkly-ai-openai-agents-1.0.2) (2026-12-07)


### Bug Fixes

* require openai-agents 0.18.1 or later in openai-agents and litellm-agents ([#318](https://github.com/launchdarkly/python-ai-sdk/issues/318)) ([fd7861e](https://github.com/launchdarkly/python-ai-sdk/commit/fd7861e00f9843ba9c82b5e76df3097db24a878b))


### Documentation

* fix the reconcile version and document dropped model parameters ([#332](https://github.com/launchdarkly/python-ai-sdk/issues/332)) ([2873c85](https://github.com/launchdarkly/python-ai-sdk/commit/2873c8542bbf4cadedecf91fcd3a31d91b6ccdce))

## [1.0.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-1.0.0...launchdarkly-ai-openai-agents-1.0.1) (2026-11-12)


### Bug Fixes

* **tools:** hand each handler only the tools its config attaches ([#279](https://github.com/launchdarkly/python-ai-sdk/issues/279)) ([4c786ef](https://github.com/launchdarkly/python-ai-sdk/commit/4c786eff17bbf48720b2fcdc35c0ae13871cfcb1))

## [1.0.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-0.3.0...launchdarkly-ai-openai-agents-1.0.0) (2026-10-30)


### ⚠ BREAKING CHANGES

* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218))
* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234))
* **client:** capture conversation content by default ([#213](https://github.com/launchdarkly/python-ai-sdk/issues/213))
* **AIC-3685:** make the internal provider helpers private ([#224](https://github.com/launchdarkly/python-ai-sdk/issues/224))
* **AIC-3687:** rename create_openai_agent_handler to create_openai_agents_handler ([#225](https://github.com/launchdarkly/python-ai-sdk/issues/225))

### Features

* **AIC-3685:** make the internal provider helpers private ([#224](https://github.com/launchdarkly/python-ai-sdk/issues/224)) ([9afdb94](https://github.com/launchdarkly/python-ai-sdk/commit/9afdb94d8fa000063c694d54e8f702eb605d4b5e))
* **AIC-3687:** rename create_openai_agent_handler to create_openai_agents_handler ([#225](https://github.com/launchdarkly/python-ai-sdk/issues/225)) ([a7cdbc0](https://github.com/launchdarkly/python-ai-sdk/commit/a7cdbc03eaf21fd632583ff80ffe2009d2c2845d))
* **client:** add result variant and value to the feature_flag span event ([#240](https://github.com/launchdarkly/python-ai-sdk/issues/240)) ([040d487](https://github.com/launchdarkly/python-ai-sdk/commit/040d487b49f159ddf3ab1a7dcc44d2b74baa7197))
* **client:** capture conversation content by default ([#213](https://github.com/launchdarkly/python-ai-sdk/issues/213)) ([77a7cf5](https://github.com/launchdarkly/python-ai-sdk/commit/77a7cf5a88be6dbfff66ea94e0e99780b2cd03df))


### Bug Fixes

* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234)) ([88e57e6](https://github.com/launchdarkly/python-ai-sdk/commit/88e57e627d0b01b6fe89961e75d9efe08a3d9fdb))
* **AIC-3573:** never send a NativeTool to the model as a function tool ([#248](https://github.com/launchdarkly/python-ai-sdk/issues/248)) ([73caeae](https://github.com/launchdarkly/python-ai-sdk/commit/73caeae69c1eda516e3ae3e144878f2b517e5f61))
* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218)) ([5860b40](https://github.com/launchdarkly/python-ai-sdk/commit/5860b40078f69febc522680ec76519c25274a606))
* **AIC-3716:** build OpenAI native graph node tools with FunctionTool ([#251](https://github.com/launchdarkly/python-ai-sdk/issues/251)) ([b859b67](https://github.com/launchdarkly/python-ai-sdk/commit/b859b67aa22ed98f2ad3bfcb901889971c860bec))
* **AIC-3726:** realign three usage IDs with the 1.0 factory names ([#252](https://github.com/launchdarkly/python-ai-sdk/issues/252)) ([1c4d904](https://github.com/launchdarkly/python-ai-sdk/commit/1c4d904e3e4e2dc813cc2655c3aed81c1de0eb85))

## [0.3.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-0.2.6...launchdarkly-ai-openai-agents-0.3.0) (2026-10-27)


### ⚠ BREAKING CHANGES

* handlers now forward the AI Config's model parameters to the provider, limited to each handler's list in TESTING.md 1.12. Configs that set parameters which used to be ignored now take effect.

### Bug Fixes

* pass AI Config model parameters through to every provider handler ([#107](https://github.com/launchdarkly/python-ai-sdk/issues/107)) ([e3afb3f](https://github.com/launchdarkly/python-ai-sdk/commit/e3afb3f2c19ebf7085f84e94cd5a53f2bbe929ae))

## [0.2.6](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-0.2.5...launchdarkly-ai-openai-agents-0.2.6) (2026-10-23)


### Features

* **client:** add configure for SDK defaults ([#158](https://github.com/launchdarkly/python-ai-sdk/issues/158)) ([3736767](https://github.com/launchdarkly/python-ai-sdk/commit/373676797cd810c04548a7c0da32b8ea5f7c02c2))
* **openai:** emit AG-UI text and tool events ([#161](https://github.com/launchdarkly/python-ai-sdk/issues/161)) ([2b1b2d4](https://github.com/launchdarkly/python-ai-sdk/commit/2b1b2d4184959afcb444effa0e92f6ca8703c93d))


### Bug Fixes

* **AIC-3571:** visit every child before its parent in reverse_traverse ([#189](https://github.com/launchdarkly/python-ai-sdk/issues/189)) ([87c73d9](https://github.com/launchdarkly/python-ai-sdk/commit/87c73d9857ced5b916753f80caa943f43e3b31ff))
* **AIC-3577:** send object tool results to the model as JSON ([#188](https://github.com/launchdarkly/python-ai-sdk/issues/188)) ([dead4bd](https://github.com/launchdarkly/python-ai-sdk/commit/dead4bdce43a1e68416a148073058da81030ab73))
* give native graph spans their LaunchDarkly identity ([#121](https://github.com/launchdarkly/python-ai-sdk/issues/121)) ([e863b6d](https://github.com/launchdarkly/python-ai-sdk/commit/e863b6d140bcc52ef058e1df374d40116bbaf762))

## [0.2.5](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-0.2.4...launchdarkly-ai-openai-agents-0.2.5) (2026-10-09)


### Features

* **AIC-3495:** record which public helpers an application calls ([#145](https://github.com/launchdarkly/python-ai-sdk/issues/145)) ([19d2c2b](https://github.com/launchdarkly/python-ai-sdk/commit/19d2c2baf35440af57ed57f12f0413e524de27fa))


### Bug Fixes

* **agents:** accept sync tool handlers on invoke and native graphs ([#134](https://github.com/launchdarkly/python-ai-sdk/issues/134)) ([4ab5020](https://github.com/launchdarkly/python-ai-sdk/commit/4ab5020a0d8da04e18b0e230f86e2e13271bb9f9))

## [0.2.4](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-0.2.3...launchdarkly-ai-openai-agents-0.2.4) (2026-09-30)


### Features

* **AIC-3211:** record each graph node as its own tracking event ([#114](https://github.com/launchdarkly/python-ai-sdk/issues/114)) ([c3c439e](https://github.com/launchdarkly/python-ai-sdk/commit/c3c439ede989ea98c43d238b80467351c5920c56))


### Bug Fixes

* **openai-agents:** accept sync tool handlers ([0ac9231](https://github.com/launchdarkly/python-ai-sdk/commit/0ac9231bfeb9b1e136c452d2553415eae6a89edd))
* **openai-agents:** accept sync tool handlers ([#119](https://github.com/launchdarkly/python-ai-sdk/issues/119)) ([656d922](https://github.com/launchdarkly/python-ai-sdk/commit/656d922a334e84ebea7aee4b871d176a96a21f96))

## [0.2.3](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-0.2.2...launchdarkly-ai-openai-agents-0.2.3) (2026-09-21)


### Features

* **AIC-3106:** add multimodal history support to graph().invoke() ([#26](https://github.com/launchdarkly/python-ai-sdk/issues/26)) ([c91132d](https://github.com/launchdarkly/python-ai-sdk/commit/c91132de81f846326457c6d397be609b7a510e35))


### Documentation

* replace stale launchdarkly-ai package name with launchdarkly-ai-python ([#40](https://github.com/launchdarkly/python-ai-sdk/issues/40)) ([3256db7](https://github.com/launchdarkly/python-ai-sdk/commit/3256db77a8f3e54c08635ea3a8157e60e5aa0f8b))

## [0.2.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-0.2.1...launchdarkly-ai-openai-agents-0.2.2) (2026-09-08)


### Bug Fixes

* document docs link in package docstrings ([#76](https://github.com/launchdarkly/python-ai-sdk/issues/76)) ([b75366d](https://github.com/launchdarkly/python-ai-sdk/commit/b75366df3a740753d45995f93d649d46e1ddf6b7))

## [0.2.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-0.2.0...launchdarkly-ai-openai-agents-0.2.1) (2026-09-08)


### Bug Fixes

* pin hatchling build backend to a metadata-compatible range ([#73](https://github.com/launchdarkly/python-ai-sdk/issues/73)) ([1f293a6](https://github.com/launchdarkly/python-ai-sdk/commit/1f293a60a772de1f7c7b3f05caba0c0b22c5591e))

## [0.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-0.1.4...launchdarkly-ai-openai-agents-0.2.0) (2026-09-08)


### ⚠ BREAKING CHANGES

* **openai-agents:** the span this handler emits is renamed from `openai.agent.run` and `openai.agent.run.stream` to `invoke_agent`. Queries selecting on the old names will not match. Prompt and completion content is no longer on spans unless the caller passes capture_content=True.

### Features

* emit $ld:ai:sdk:info event per AI package ([#62](https://github.com/launchdarkly/python-ai-sdk/issues/62)) ([65136a3](https://github.com/launchdarkly/python-ai-sdk/commit/65136a3aa07d1245b28c38a7f38946a3c75a4516))
* gate the judge explanation on capture_content ([8a66365](https://github.com/launchdarkly/python-ai-sdk/commit/8a66365059386b637d43c96c56b659867decb047))
* **openai-agents:** emit invoke_agent, chat and execute_tool spans ([c5331eb](https://github.com/launchdarkly/python-ai-sdk/commit/c5331eb7d251ceec09b3802ef8955c5af6a9c20b))
* record judge scores as gen_ai.evaluation.result ([#43](https://github.com/launchdarkly/python-ai-sdk/issues/43)) ([7c8b0c9](https://github.com/launchdarkly/python-ai-sdk/commit/7c8b0c9820655c4a909366ad05d20c78050c4d17))


### Bug Fixes

* **openai-agents:** cancel the Runner even when there are no spans ([d9caaac](https://github.com/launchdarkly/python-ai-sdk/commit/d9caaac524cf9f3d26d989a43fcea241a22fd00e))
* **openai-agents:** close the tool span when the SDK reports no call id ([1d66254](https://github.com/launchdarkly/python-ai-sdk/commit/1d66254e0435f1340cd34e88a41046b8b1ad9d83))
* **openai-agents:** end the chat span the hook already stopped tracking ([9aecf05](https://github.com/launchdarkly/python-ai-sdk/commit/9aecf0575e27d573e0bc481ea1e7e0dedbe827e8))
* **openai-agents:** forward capture_content from the convenience wrapper ([a2440e4](https://github.com/launchdarkly/python-ai-sdk/commit/a2440e45131997bfbe518ee7cff231b6b1f1c65d))
* **openai-agents:** keep a tool span trackable when its content will not serialise ([32eb830](https://github.com/launchdarkly/python-ai-sdk/commit/32eb830899c464947e6dbd669806b7951402273d))
* **openai-agents:** keep the spans of a cancelled run ([063a392](https://github.com/launchdarkly/python-ai-sdk/commit/063a39271ec979c5977e7a0022d903299cebc614))
* **openai-agents:** put the input content write inside the guard too ([ead8ed5](https://github.com/launchdarkly/python-ai-sdk/commit/ead8ed586f3b71793249f24d1b9ba2197bae73ef))
* **openai-agents:** report a cancelled stream as cancelled, not abandoned ([2b246d0](https://github.com/launchdarkly/python-ai-sdk/commit/2b246d0f7483f4e7f9d4fe06658cdc028afdeed7))
* **openai-agents:** report tool arguments as an object, not a JSON string ([c646b6a](https://github.com/launchdarkly/python-ai-sdk/commit/c646b6a8a98831a2c64252886385a25473d8ec65))
* **openai-agents:** stop double-counting a failed run's token spend ([8991dd5](https://github.com/launchdarkly/python-ai-sdk/commit/8991dd5233915f4e18e142d561a53174c7075c53))
* **openai-agents:** stop tying token accounting to span creation ([0aa7241](https://github.com/launchdarkly/python-ai-sdk/commit/0aa72413907743d8e21c0f5616bd29b51ee1e789))
* **openai-agents:** take the run total from the Runner, not from the hooks ([64cd458](https://github.com/launchdarkly/python-ai-sdk/commit/64cd4588a50c1333a3e9681c5ec34ea214b82f53))


### Documentation

* describe the span tree the SDK now emits ([bc7815a](https://github.com/launchdarkly/python-ai-sdk/commit/bc7815a61e46c96df9cd786b20bfceb7d8b13334))
* describe the span tree the SDK now emits ([#37](https://github.com/launchdarkly/python-ai-sdk/issues/37)) ([6a82ef5](https://github.com/launchdarkly/python-ai-sdk/commit/6a82ef5d1fdbae2b1228f9325d960979bcf50881))

## [0.1.4](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-0.1.3...launchdarkly-ai-openai-agents-0.1.4) (2026-08-07)


### Bug Fixes

* update module docstrings across all packages ([1c53ea3](https://github.com/launchdarkly/python-ai-sdk/commit/1c53ea3c248c5d3b4f5a553ae71d9a6fa9144bcc))
* update module docstrings across all packages ([#24](https://github.com/launchdarkly/python-ai-sdk/issues/24)) ([3b5f82b](https://github.com/launchdarkly/python-ai-sdk/commit/3b5f82b7b65eee735fee5a49d28c8bd6a7feb3dc))

## [0.1.3](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-0.1.2...launchdarkly-ai-openai-agents-0.1.3) (2026-08-07)


### Bug Fixes

* add missing contents:read permission to release jobs ([b33d50f](https://github.com/launchdarkly/python-ai-sdk/commit/b33d50f2d6726b88d6515c9e9d334ae11cb5e159))
* add missing contents:read permission to release jobs ([#21](https://github.com/launchdarkly/python-ai-sdk/issues/21)) ([da72e1a](https://github.com/launchdarkly/python-ai-sdk/commit/da72e1a079b02a14e62d615b53cb08e2b44e7ba8))

## [0.1.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-agents-0.1.1...launchdarkly-ai-openai-agents-0.1.2) (2026-08-07)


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
