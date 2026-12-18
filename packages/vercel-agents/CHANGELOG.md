# Changelog

## [1.1.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-vercel-agents-1.0.2...launchdarkly-ai-vercel-agents-1.1.0) (2026-12-17)


### Features

* **client:** report cancelled calls and the tokens a failed call spent ([#352](https://github.com/launchdarkly/python-ai-sdk/issues/352)) ([0289a92](https://github.com/launchdarkly/python-ai-sdk/commit/0289a9214425f5e287bd39ebd8cec7b29a1e5a1f))
* **langchain:** route Gemini configs to ChatGoogleGenerativeAI ([#320](https://github.com/launchdarkly/python-ai-sdk/issues/320)) ([6a10959](https://github.com/launchdarkly/python-ai-sdk/commit/6a109593b91a7f806f31382605d5352de96808da))
* report cache tokens in offline eval generation event usage ([#355](https://github.com/launchdarkly/python-ai-sdk/issues/355)) ([5f65f22](https://github.com/launchdarkly/python-ai-sdk/commit/5f65f2222a42563bb036f78b56bbc55c2ef05813))


### Bug Fixes

* **ai:** raise the ai-server floor, document opencode timeout and failure tracking ([#353](https://github.com/launchdarkly/python-ai-sdk/issues/353)) ([e1ca18e](https://github.com/launchdarkly/python-ai-sdk/commit/e1ca18efe061b7f1ed199d383ff1833c5c994769))
* mark failed tool spans with error.type tool_error ([#319](https://github.com/launchdarkly/python-ai-sdk/issues/319)) ([ae10821](https://github.com/launchdarkly/python-ai-sdk/commit/ae108218d2ec7c1fa68b23e08a38173735076f09))
* track each native graph node under its own run id ([#345](https://github.com/launchdarkly/python-ai-sdk/issues/345)) ([b37b7f2](https://github.com/launchdarkly/python-ai-sdk/commit/b37b7f2def5937d6d95334aaa54f716b02f955d7))
* **vercel-agents:** pin Bedrock model.region on AI Gateway and map full Bedrock ids ([#289](https://github.com/launchdarkly/python-ai-sdk/issues/289)) ([67cdddf](https://github.com/launchdarkly/python-ai-sdk/commit/67cdddf8138fba811579d51933dd79a3068230b2))


### Documentation

* **vercel:** document the Bedrock region behaviour on the AI Gateway ([#354](https://github.com/launchdarkly/python-ai-sdk/issues/354)) ([e3da601](https://github.com/launchdarkly/python-ai-sdk/commit/e3da601b92863fe81b263f59cc8a0f9c7fd8b3ba))

## [1.0.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-vercel-agents-1.0.1...launchdarkly-ai-vercel-agents-1.0.2) (2026-11-24)


### Bug Fixes

* write aws.bedrock as the Bedrock provider name in the Vercel, LiteLLM and OpenCode handlers ([#298](https://github.com/launchdarkly/python-ai-sdk/issues/298)) ([623e159](https://github.com/launchdarkly/python-ai-sdk/commit/623e15956a48c87fa14d575605623b2171d64a1a))

## [1.0.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-vercel-agents-1.0.0...launchdarkly-ai-vercel-agents-1.0.1) (2026-11-12)


### Bug Fixes

* **tools:** hand each handler only the tools its config attaches ([#279](https://github.com/launchdarkly/python-ai-sdk/issues/279)) ([4c786ef](https://github.com/launchdarkly/python-ai-sdk/commit/4c786eff17bbf48720b2fcdc35c0ae13871cfcb1))

## [1.0.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-vercel-agents-0.2.0...launchdarkly-ai-vercel-agents-1.0.0) (2026-10-30)


### ⚠ BREAKING CHANGES

* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218))
* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234))

### Features

* **client:** add result variant and value to the feature_flag span event ([#240](https://github.com/launchdarkly/python-ai-sdk/issues/240)) ([040d487](https://github.com/launchdarkly/python-ai-sdk/commit/040d487b49f159ddf3ab1a7dcc44d2b74baa7197))


### Bug Fixes

* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234)) ([88e57e6](https://github.com/launchdarkly/python-ai-sdk/commit/88e57e627d0b01b6fe89961e75d9efe08a3d9fdb))
* **AIC-3573:** never send a NativeTool to the model as a function tool ([#248](https://github.com/launchdarkly/python-ai-sdk/issues/248)) ([73caeae](https://github.com/launchdarkly/python-ai-sdk/commit/73caeae69c1eda516e3ae3e144878f2b517e5f61))
* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218)) ([5860b40](https://github.com/launchdarkly/python-ai-sdk/commit/5860b40078f69febc522680ec76519c25274a606))

## [0.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-vercel-agents-0.1.1...launchdarkly-ai-vercel-agents-0.2.0) (2026-10-27)


### ⚠ BREAKING CHANGES

* handlers now forward the AI Config's model parameters to the provider, limited to each handler's list in TESTING.md 1.12. Configs that set parameters which used to be ignored now take effect.

### Bug Fixes

* pass AI Config model parameters through to every provider handler ([#107](https://github.com/launchdarkly/python-ai-sdk/issues/107)) ([e3afb3f](https://github.com/launchdarkly/python-ai-sdk/commit/e3afb3f2c19ebf7085f84e94cd5a53f2bbe929ae))

## [0.1.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-vercel-agents-0.1.0...launchdarkly-ai-vercel-agents-0.1.1) (2026-10-23)


### Features

* **AIC-3408:** add Vercel AI SDK messages and agents adapters ([#103](https://github.com/launchdarkly/python-ai-sdk/issues/103)) ([64d679e](https://github.com/launchdarkly/python-ai-sdk/commit/64d679e6dbf7125a08a4728a1acb5bbac3a2f39e))
