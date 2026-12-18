# Changelog

## [1.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-1.1.1...launchdarkly-ai-openai-messages-1.2.0) (2026-12-17)


### Features

* **client:** report cancelled calls and the tokens a failed call spent ([#352](https://github.com/launchdarkly/python-ai-sdk/issues/352)) ([0289a92](https://github.com/launchdarkly/python-ai-sdk/commit/0289a9214425f5e287bd39ebd8cec7b29a1e5a1f))
* report cache tokens in offline eval generation event usage ([#355](https://github.com/launchdarkly/python-ai-sdk/issues/355)) ([5f65f22](https://github.com/launchdarkly/python-ai-sdk/commit/5f65f2222a42563bb036f78b56bbc55c2ef05813))


### Bug Fixes

* **client:** write tool span payloads as compact UTF-8 JSON ([#317](https://github.com/launchdarkly/python-ai-sdk/issues/317)) ([d9a40a4](https://github.com/launchdarkly/python-ai-sdk/commit/d9a40a4fa8f916adb5f6bdc1bf49ec955de20a3c))
* mark failed tool spans with error.type tool_error ([#319](https://github.com/launchdarkly/python-ai-sdk/issues/319)) ([ae10821](https://github.com/launchdarkly/python-ai-sdk/commit/ae108218d2ec7c1fa68b23e08a38173735076f09))

## [1.1.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-1.1.0...launchdarkly-ai-openai-messages-1.1.1) (2026-12-07)


### Bug Fixes

* classify prompt_cache_options and support langchain-openai 1.8.5 ([#325](https://github.com/launchdarkly/python-ai-sdk/issues/325)) ([2724c5c](https://github.com/launchdarkly/python-ai-sdk/commit/2724c5c0fe87cc0a3b3ab9cb2712a7d9883a6134))


### Documentation

* fix the reconcile version and document dropped model parameters ([#332](https://github.com/launchdarkly/python-ai-sdk/issues/332)) ([2873c85](https://github.com/launchdarkly/python-ai-sdk/commit/2873c8542bbf4cadedecf91fcd3a31d91b6ccdce))

## [1.1.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-1.0.0...launchdarkly-ai-openai-messages-1.1.0) (2026-11-12)


### Features

* add max_retries to the messages handler factories ([#214](https://github.com/launchdarkly/python-ai-sdk/issues/214)) ([c08aea8](https://github.com/launchdarkly/python-ai-sdk/commit/c08aea84a6ef4558e6b943f4a302496f7f24d898))


### Bug Fixes

* **tools:** hand each handler only the tools its config attaches ([#279](https://github.com/launchdarkly/python-ai-sdk/issues/279)) ([4c786ef](https://github.com/launchdarkly/python-ai-sdk/commit/4c786eff17bbf48720b2fcdc35c0ae13871cfcb1))

## [1.0.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-0.3.0...launchdarkly-ai-openai-messages-1.0.0) (2026-10-30)


### ⚠ BREAKING CHANGES

* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218))
* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234))
* **client:** capture conversation content by default ([#213](https://github.com/launchdarkly/python-ai-sdk/issues/213))

### Features

* **client:** add result variant and value to the feature_flag span event ([#240](https://github.com/launchdarkly/python-ai-sdk/issues/240)) ([040d487](https://github.com/launchdarkly/python-ai-sdk/commit/040d487b49f159ddf3ab1a7dcc44d2b74baa7197))
* **client:** capture conversation content by default ([#213](https://github.com/launchdarkly/python-ai-sdk/issues/213)) ([77a7cf5](https://github.com/launchdarkly/python-ai-sdk/commit/77a7cf5a88be6dbfff66ea94e0e99780b2cd03df))


### Bug Fixes

* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234)) ([88e57e6](https://github.com/launchdarkly/python-ai-sdk/commit/88e57e627d0b01b6fe89961e75d9efe08a3d9fdb))
* **AIC-3573:** never send a NativeTool to the model as a function tool ([#248](https://github.com/launchdarkly/python-ai-sdk/issues/248)) ([73caeae](https://github.com/launchdarkly/python-ai-sdk/commit/73caeae69c1eda516e3ae3e144878f2b517e5f61))
* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218)) ([5860b40](https://github.com/launchdarkly/python-ai-sdk/commit/5860b40078f69febc522680ec76519c25274a606))
* **AIC-3726:** realign three usage IDs with the 1.0 factory names ([#252](https://github.com/launchdarkly/python-ai-sdk/issues/252)) ([1c4d904](https://github.com/launchdarkly/python-ai-sdk/commit/1c4d904e3e4e2dc813cc2655c3aed81c1de0eb85))

## [0.3.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-0.2.5...launchdarkly-ai-openai-messages-0.3.0) (2026-10-27)


### ⚠ BREAKING CHANGES

* handlers now forward the AI Config's model parameters to the provider, limited to each handler's list in TESTING.md 1.12. Configs that set parameters which used to be ignored now take effect.

### Bug Fixes

* pass AI Config model parameters through to every provider handler ([#107](https://github.com/launchdarkly/python-ai-sdk/issues/107)) ([e3afb3f](https://github.com/launchdarkly/python-ai-sdk/commit/e3afb3f2c19ebf7085f84e94cd5a53f2bbe929ae))

## [0.2.5](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-0.2.4...launchdarkly-ai-openai-messages-0.2.5) (2026-10-23)


### Features

* **client:** add configure for SDK defaults ([#158](https://github.com/launchdarkly/python-ai-sdk/issues/158)) ([3736767](https://github.com/launchdarkly/python-ai-sdk/commit/373676797cd810c04548a7c0da32b8ea5f7c02c2))
* **openai:** emit AG-UI text and tool events ([#161](https://github.com/launchdarkly/python-ai-sdk/issues/161)) ([2b1b2d4](https://github.com/launchdarkly/python-ai-sdk/commit/2b1b2d4184959afcb444effa0e92f6ca8703c93d))


### Bug Fixes

* **AIC-3577:** send object tool results to the model as JSON ([#188](https://github.com/launchdarkly/python-ai-sdk/issues/188)) ([dead4bd](https://github.com/launchdarkly/python-ai-sdk/commit/dead4bdce43a1e68416a148073058da81030ab73))

## [0.2.4](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-0.2.3...launchdarkly-ai-openai-messages-0.2.4) (2026-10-09)


### Features

* **AIC-3495:** record which public helpers an application calls ([#145](https://github.com/launchdarkly/python-ai-sdk/issues/145)) ([19d2c2b](https://github.com/launchdarkly/python-ai-sdk/commit/19d2c2baf35440af57ed57f12f0413e524de27fa))

## [0.2.3](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-0.2.2...launchdarkly-ai-openai-messages-0.2.3) (2026-09-21)


### Features

* **AIC-3106:** add multimodal history support to graph().invoke() ([#26](https://github.com/launchdarkly/python-ai-sdk/issues/26)) ([c91132d](https://github.com/launchdarkly/python-ai-sdk/commit/c91132de81f846326457c6d397be609b7a510e35))


### Documentation

* replace stale launchdarkly-ai package name with launchdarkly-ai-python ([#40](https://github.com/launchdarkly/python-ai-sdk/issues/40)) ([3256db7](https://github.com/launchdarkly/python-ai-sdk/commit/3256db77a8f3e54c08635ea3a8157e60e5aa0f8b))

## [0.2.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-0.2.1...launchdarkly-ai-openai-messages-0.2.2) (2026-09-08)


### Bug Fixes

* document docs link in package docstrings ([#76](https://github.com/launchdarkly/python-ai-sdk/issues/76)) ([b75366d](https://github.com/launchdarkly/python-ai-sdk/commit/b75366df3a740753d45995f93d649d46e1ddf6b7))

## [0.2.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-0.2.0...launchdarkly-ai-openai-messages-0.2.1) (2026-09-08)


### Bug Fixes

* pin hatchling build backend to a metadata-compatible range ([#73](https://github.com/launchdarkly/python-ai-sdk/issues/73)) ([1f293a6](https://github.com/launchdarkly/python-ai-sdk/commit/1f293a60a772de1f7c7b3f05caba0c0b22c5591e))

## [0.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-0.1.4...launchdarkly-ai-openai-messages-0.2.0) (2026-09-08)


### ⚠ BREAKING CHANGES

* **openai-messages:** the span this handler emits is renamed from `openai.response` and `openai.response.stream` to `invoke_agent`. Queries selecting on the old names will not match. Prompt and completion content is no longer on spans unless the caller passes capture_content=True.

### Features

* emit $ld:ai:sdk:info event per AI package ([#62](https://github.com/launchdarkly/python-ai-sdk/issues/62)) ([65136a3](https://github.com/launchdarkly/python-ai-sdk/commit/65136a3aa07d1245b28c38a7f38946a3c75a4516))
* gate the judge explanation on capture_content ([8a66365](https://github.com/launchdarkly/python-ai-sdk/commit/8a66365059386b637d43c96c56b659867decb047))
* **openai-messages:** emit invoke_agent, chat and execute_tool spans ([17ad375](https://github.com/launchdarkly/python-ai-sdk/commit/17ad3751d8ef286826140c86116d1c978f3bf264))
* record judge scores as gen_ai.evaluation.result ([#43](https://github.com/launchdarkly/python-ai-sdk/issues/43)) ([7c8b0c9](https://github.com/launchdarkly/python-ai-sdk/commit/7c8b0c9820655c4a909366ad05d20c78050c4d17))


### Bug Fixes

* **openai-messages:** close the tool span a cancelled tool leaves open ([35a254d](https://github.com/launchdarkly/python-ai-sdk/commit/35a254d0660a84c0eff606bd907efdc922635990))
* **openai-messages:** drop output items that produced no content ([66bacd0](https://github.com/launchdarkly/python-ai-sdk/commit/66bacd06c0eaf0a0b13d39c55924b7266730e7ad))
* **openai-messages:** fail the streaming chat span, and keep its tokens ([83f8684](https://github.com/launchdarkly/python-ai-sdk/commit/83f8684af2a01ab3111b9eea2cfc4aa6a3df5b26))
* **openai-messages:** forward capture_content from the convenience wrapper ([495391f](https://github.com/launchdarkly/python-ai-sdk/commit/495391f2acd5752de3fe232162fc2b8936f6376f))
* **openai-messages:** keep every chat-span write inside the guard that ends it ([a4fed91](https://github.com/launchdarkly/python-ai-sdk/commit/a4fed91da4c6d2239efef0f6c5ff8fedf0526c23))
* **openai-messages:** keep the spans of a cancelled run ([c93a902](https://github.com/launchdarkly/python-ai-sdk/commit/c93a902a7d077adb50e561b5ebb01fd69b5335b2))
* **openai-messages:** keep the tokens a turn already cost when its content fails ([8501379](https://github.com/launchdarkly/python-ai-sdk/commit/85013797c826d93247ac3dedc236d85f1f20321e))
* **openai-messages:** record a tool result inside the guard that ends its span ([6b9813b](https://github.com/launchdarkly/python-ai-sdk/commit/6b9813bfee06cd647321ca8cafa4d665c0406efd))
* **openai-messages:** report a cancelled stream as cancelled, not abandoned ([76c4cef](https://github.com/launchdarkly/python-ai-sdk/commit/76c4cefc7b6e476b91540b0e3397bdba2f384a23))
* **openai-messages:** report tool arguments as an object, not a JSON string ([a6b9da9](https://github.com/launchdarkly/python-ai-sdk/commit/a6b9da9e0b268fa47d8c0b6dbf92de066ede3eaa))


### Documentation

* describe the span tree the SDK now emits ([bc7815a](https://github.com/launchdarkly/python-ai-sdk/commit/bc7815a61e46c96df9cd786b20bfceb7d8b13334))
* describe the span tree the SDK now emits ([#37](https://github.com/launchdarkly/python-ai-sdk/issues/37)) ([6a82ef5](https://github.com/launchdarkly/python-ai-sdk/commit/6a82ef5d1fdbae2b1228f9325d960979bcf50881))

## [0.1.4](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-0.1.3...launchdarkly-ai-openai-messages-0.1.4) (2026-08-07)


### Bug Fixes

* update module docstrings across all packages ([1c53ea3](https://github.com/launchdarkly/python-ai-sdk/commit/1c53ea3c248c5d3b4f5a553ae71d9a6fa9144bcc))
* update module docstrings across all packages ([#24](https://github.com/launchdarkly/python-ai-sdk/issues/24)) ([3b5f82b](https://github.com/launchdarkly/python-ai-sdk/commit/3b5f82b7b65eee735fee5a49d28c8bd6a7feb3dc))

## [0.1.3](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-0.1.2...launchdarkly-ai-openai-messages-0.1.3) (2026-08-07)


### Bug Fixes

* add missing contents:read permission to release jobs ([b33d50f](https://github.com/launchdarkly/python-ai-sdk/commit/b33d50f2d6726b88d6515c9e9d334ae11cb5e159))
* add missing contents:read permission to release jobs ([#21](https://github.com/launchdarkly/python-ai-sdk/issues/21)) ([da72e1a](https://github.com/launchdarkly/python-ai-sdk/commit/da72e1a079b02a14e62d615b53cb08e2b44e7ba8))

## [0.1.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-openai-messages-0.1.1...launchdarkly-ai-openai-messages-0.1.2) (2026-08-07)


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
