# Changelog

## [1.1.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-opencode-agents-1.0.3...launchdarkly-ai-opencode-agents-1.1.0) (2026-12-17)


### Features

* **client:** report cancelled calls and the tokens a failed call spent ([#352](https://github.com/launchdarkly/python-ai-sdk/issues/352)) ([0289a92](https://github.com/launchdarkly/python-ai-sdk/commit/0289a9214425f5e287bd39ebd8cec7b29a1e5a1f))
* **langchain:** route Gemini configs to ChatGoogleGenerativeAI ([#320](https://github.com/launchdarkly/python-ai-sdk/issues/320)) ([6a10959](https://github.com/launchdarkly/python-ai-sdk/commit/6a109593b91a7f806f31382605d5352de96808da))
* **shadow-requests:** promote shadow requests to core config() ([#346](https://github.com/launchdarkly/python-ai-sdk/issues/346)) ([e6aa573](https://github.com/launchdarkly/python-ai-sdk/commit/e6aa573f2da86c3967c3e4369f7152cbad16edd3))


### Bug Fixes

* **ai:** raise the ai-server floor, document opencode timeout and failure tracking ([#353](https://github.com/launchdarkly/python-ai-sdk/issues/353)) ([e1ca18e](https://github.com/launchdarkly/python-ai-sdk/commit/e1ca18efe061b7f1ed199d383ff1833c5c994769))
* mark failed tool spans with error.type tool_error ([#319](https://github.com/launchdarkly/python-ai-sdk/issues/319)) ([ae10821](https://github.com/launchdarkly/python-ai-sdk/commit/ae108218d2ec7c1fa68b23e08a38173735076f09))

## [1.0.3](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-opencode-agents-1.0.2...launchdarkly-ai-opencode-agents-1.0.3) (2026-12-07)


### Bug Fixes

* **opencode-agents:** allow longer message reads for caller-bounded turns ([#339](https://github.com/launchdarkly/python-ai-sdk/issues/339)) ([8866d9e](https://github.com/launchdarkly/python-ai-sdk/commit/8866d9e7cb4cfc88890dfa02d9e427a3e6fe372f))

## [1.0.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-opencode-agents-1.0.1...launchdarkly-ai-opencode-agents-1.0.2) (2026-11-24)


### Bug Fixes

* **opencode-agents:** capture tool failure details in spans ([#316](https://github.com/launchdarkly/python-ai-sdk/issues/316)) ([82f38ec](https://github.com/launchdarkly/python-ai-sdk/commit/82f38ecf6b7cf763912423b4c54e880ddcbefc8e))
* **opencode-agents:** report the resolved Bedrock request model ([#322](https://github.com/launchdarkly/python-ai-sdk/issues/322)) ([4fbd542](https://github.com/launchdarkly/python-ai-sdk/commit/4fbd542f332cbe095ce9a793595f9c4bee397217))
* write aws.bedrock as the Bedrock provider name in the Vercel, LiteLLM and OpenCode handlers ([#298](https://github.com/launchdarkly/python-ai-sdk/issues/298)) ([623e159](https://github.com/launchdarkly/python-ai-sdk/commit/623e15956a48c87fa14d575605623b2171d64a1a))

## [1.0.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-opencode-agents-1.0.0...launchdarkly-ai-opencode-agents-1.0.1) (2026-11-12)


### Bug Fixes

* **opencode-agents:** apply Bedrock model.region inference-profile prefix ([#282](https://github.com/launchdarkly/python-ai-sdk/issues/282)) ([349a7ad](https://github.com/launchdarkly/python-ai-sdk/commit/349a7ad099edc4749a916c4dc3cab34a28171189))

## [1.0.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-opencode-agents-0.3.0...launchdarkly-ai-opencode-agents-1.0.0) (2026-10-30)


### ⚠ BREAKING CHANGES

* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218))
* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234))

### Features

* **client:** add result variant and value to the feature_flag span event ([#240](https://github.com/launchdarkly/python-ai-sdk/issues/240)) ([040d487](https://github.com/launchdarkly/python-ai-sdk/commit/040d487b49f159ddf3ab1a7dcc44d2b74baa7197))


### Bug Fixes

* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234)) ([88e57e6](https://github.com/launchdarkly/python-ai-sdk/commit/88e57e627d0b01b6fe89961e75d9efe08a3d9fdb))
* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218)) ([5860b40](https://github.com/launchdarkly/python-ai-sdk/commit/5860b40078f69febc522680ec76519c25274a606))

## [0.3.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-opencode-agents-0.2.0...launchdarkly-ai-opencode-agents-0.3.0) (2026-10-27)


### ⚠ BREAKING CHANGES

* **opencode-agents:** honor AI Config tools ([#216](https://github.com/launchdarkly/python-ai-sdk/issues/216))
* handlers now forward the AI Config's model parameters to the provider, limited to each handler's list in TESTING.md 1.12. Configs that set parameters which used to be ignored now take effect.

### Experimental

* **evaluations:** normalize text behaviors ([7cee8c8](https://github.com/launchdarkly/python-ai-sdk/commit/7cee8c8667ecfa2ec4b939accbcb1c633071e81a))


### Features

* **opencode-agents:** honor AI Config tools ([#216](https://github.com/launchdarkly/python-ai-sdk/issues/216)) ([b5a63ec](https://github.com/launchdarkly/python-ai-sdk/commit/b5a63ecc9fb45ae2c65e89bc3a57167bce2ce14c))


### Bug Fixes

* **client:** show a judge an output of 0 or false, and render non-string values as JSON ([7cee8c8](https://github.com/launchdarkly/python-ai-sdk/commit/7cee8c8667ecfa2ec4b939accbcb1c633071e81a))
* pass AI Config model parameters through to every provider handler ([#107](https://github.com/launchdarkly/python-ai-sdk/issues/107)) ([e3afb3f](https://github.com/launchdarkly/python-ai-sdk/commit/e3afb3f2c19ebf7085f84e94cd5a53f2bbe929ae))

## [0.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-opencode-agents-0.1.0...launchdarkly-ai-opencode-agents-0.2.0) (2026-10-23)


### ⚠ BREAKING CHANGES

* **opencode:** start and stop opencode serve in the handler ([#198](https://github.com/launchdarkly/python-ai-sdk/issues/198))

### Features

* **opencode-agents:** add an OpenCode handler ([#159](https://github.com/launchdarkly/python-ai-sdk/issues/159)) ([fc08e8c](https://github.com/launchdarkly/python-ai-sdk/commit/fc08e8c383bfb6e5e505b7a07d57f5bd9dd79a11))
* **opencode-agents:** emit the AG-UI text and tool subset ([#162](https://github.com/launchdarkly/python-ai-sdk/issues/162)) ([7677621](https://github.com/launchdarkly/python-ai-sdk/commit/7677621a88ba433a2117b1b5a007631cbf7d74d0))
* **opencode-agents:** open one OpenCode session per call ([#179](https://github.com/launchdarkly/python-ai-sdk/issues/179)) ([b225113](https://github.com/launchdarkly/python-ai-sdk/commit/b225113d66bbc980cb72c3007620bca061ab6035))
* **opencode-agents:** render agent instruction templates ([#182](https://github.com/launchdarkly/python-ai-sdk/issues/182)) ([83175aa](https://github.com/launchdarkly/python-ai-sdk/commit/83175aa680dc18697ddcc1d17863cdfdaf08d7e6))
* **opencode:** start and stop opencode serve in the handler ([#198](https://github.com/launchdarkly/python-ai-sdk/issues/198)) ([0748dcf](https://github.com/launchdarkly/python-ai-sdk/commit/0748dcf209076f98cffa38fc59d1987293d5015f))


### Bug Fixes

* **opencode-agents:** own the HTTP client ([#194](https://github.com/launchdarkly/python-ai-sdk/issues/194)) ([ed2d419](https://github.com/launchdarkly/python-ai-sdk/commit/ed2d41914ee3f843fe087d754914cd4f2ae1dac8))
* **opencode-agents:** skip judges and record structured history ([#177](https://github.com/launchdarkly/python-ai-sdk/issues/177)) ([6fadf1d](https://github.com/launchdarkly/python-ai-sdk/commit/6fadf1da3abc49c0a82ffc4c2532484aceac8d76))

## Changelog

## Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
