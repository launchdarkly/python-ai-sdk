# Changelog

## [1.1.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-litellm-agents-1.0.3...launchdarkly-ai-litellm-agents-1.1.0) (2026-12-17)


### Features

* **client:** report cancelled calls and the tokens a failed call spent ([#352](https://github.com/launchdarkly/python-ai-sdk/issues/352)) ([0289a92](https://github.com/launchdarkly/python-ai-sdk/commit/0289a9214425f5e287bd39ebd8cec7b29a1e5a1f))
* **langchain:** route Gemini configs to ChatGoogleGenerativeAI ([#320](https://github.com/launchdarkly/python-ai-sdk/issues/320)) ([6a10959](https://github.com/launchdarkly/python-ai-sdk/commit/6a109593b91a7f806f31382605d5352de96808da))
* report cache tokens in offline eval generation event usage ([#355](https://github.com/launchdarkly/python-ai-sdk/issues/355)) ([5f65f22](https://github.com/launchdarkly/python-ai-sdk/commit/5f65f2222a42563bb036f78b56bbc55c2ef05813))


### Bug Fixes

* **ai:** raise the ai-server floor, document opencode timeout and failure tracking ([#353](https://github.com/launchdarkly/python-ai-sdk/issues/353)) ([e1ca18e](https://github.com/launchdarkly/python-ai-sdk/commit/e1ca18efe061b7f1ed199d383ff1833c5c994769))
* mark failed tool spans with error.type tool_error ([#319](https://github.com/launchdarkly/python-ai-sdk/issues/319)) ([ae10821](https://github.com/launchdarkly/python-ai-sdk/commit/ae108218d2ec7c1fa68b23e08a38173735076f09))
* track each native graph node under its own run id ([#345](https://github.com/launchdarkly/python-ai-sdk/issues/345)) ([b37b7f2](https://github.com/launchdarkly/python-ai-sdk/commit/b37b7f2def5937d6d95334aaa54f716b02f955d7))

## [1.0.3](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-litellm-agents-1.0.2...launchdarkly-ai-litellm-agents-1.0.3) (2026-12-07)


### Bug Fixes

* require openai-agents 0.18.1 or later in openai-agents and litellm-agents ([#318](https://github.com/launchdarkly/python-ai-sdk/issues/318)) ([fd7861e](https://github.com/launchdarkly/python-ai-sdk/commit/fd7861e00f9843ba9c82b5e76df3097db24a878b))


### Documentation

* fix the reconcile version and document dropped model parameters ([#332](https://github.com/launchdarkly/python-ai-sdk/issues/332)) ([2873c85](https://github.com/launchdarkly/python-ai-sdk/commit/2873c8542bbf4cadedecf91fcd3a31d91b6ccdce))

## [1.0.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-litellm-agents-1.0.1...launchdarkly-ai-litellm-agents-1.0.2) (2026-11-24)


### Bug Fixes

* write aws.bedrock as the Bedrock provider name in the Vercel, LiteLLM and OpenCode handlers ([#298](https://github.com/launchdarkly/python-ai-sdk/issues/298)) ([623e159](https://github.com/launchdarkly/python-ai-sdk/commit/623e15956a48c87fa14d575605623b2171d64a1a))

## [1.0.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-litellm-agents-1.0.0...launchdarkly-ai-litellm-agents-1.0.1) (2026-11-12)


### Bug Fixes

* **litellm-agents:** apply Bedrock model.region inference-profile prefix ([#283](https://github.com/launchdarkly/python-ai-sdk/issues/283)) ([edf9b5c](https://github.com/launchdarkly/python-ai-sdk/commit/edf9b5c8b556b59131d405a23f79cff9075a4c22))
* **tools:** hand each handler only the tools its config attaches ([#279](https://github.com/launchdarkly/python-ai-sdk/issues/279)) ([4c786ef](https://github.com/launchdarkly/python-ai-sdk/commit/4c786eff17bbf48720b2fcdc35c0ae13871cfcb1))

## [1.0.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-litellm-agents-0.2.0...launchdarkly-ai-litellm-agents-1.0.0) (2026-10-30)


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

## [0.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-litellm-agents-0.1.1...launchdarkly-ai-litellm-agents-0.2.0) (2026-10-27)


### ⚠ BREAKING CHANGES

* handlers now forward the AI Config's model parameters to the provider, limited to each handler's list in TESTING.md 1.12. Configs that set parameters which used to be ignored now take effect.

### Bug Fixes

* pass AI Config model parameters through to every provider handler ([#107](https://github.com/launchdarkly/python-ai-sdk/issues/107)) ([e3afb3f](https://github.com/launchdarkly/python-ai-sdk/commit/e3afb3f2c19ebf7085f84e94cd5a53f2bbe929ae))

## [0.1.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-litellm-agents-0.1.0...launchdarkly-ai-litellm-agents-0.1.1) (2026-10-23)


### Features

* add LiteLLM messages and agents integrations ([#102](https://github.com/launchdarkly/python-ai-sdk/issues/102)) ([f2e9886](https://github.com/launchdarkly/python-ai-sdk/commit/f2e9886194d701f635b0c5074c6b5b6dd1427a73))
