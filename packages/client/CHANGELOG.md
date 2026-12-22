# Changelog

## [1.4.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-1.3.0...launchdarkly-ai-server-1.4.0) (2026-12-22)


### Features

* **code-defined:** resolve code-defined prompts and agents against AI Configs ([#348](https://github.com/launchdarkly/python-ai-sdk/issues/348)) ([7fe9545](https://github.com/launchdarkly/python-ai-sdk/commit/7fe9545cb4c7a94749d509e1f29f6a646c8160f9))
* **google-adk-agents:** add the Google ADK agents handler ([#106](https://github.com/launchdarkly/python-ai-sdk/issues/106)) ([dcd6454](https://github.com/launchdarkly/python-ai-sdk/commit/dcd64546ad0c4dfb3b728c879da84f65a3946367))

## [1.3.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-1.2.1...launchdarkly-ai-server-1.3.0) (2026-12-17)


### Features

* add launchdarkly.environment.id to every root span, shadows included ([#331](https://github.com/launchdarkly/python-ai-sdk/issues/331)) ([01d6d24](https://github.com/launchdarkly/python-ai-sdk/commit/01d6d242e47d24d772bb85455e85fa57de86e8e7))
* **client:** report cancelled calls and the tokens a failed call spent ([#352](https://github.com/launchdarkly/python-ai-sdk/issues/352)) ([0289a92](https://github.com/launchdarkly/python-ai-sdk/commit/0289a9214425f5e287bd39ebd8cec7b29a1e5a1f))
* **langchain:** route Gemini configs to ChatGoogleGenerativeAI ([#320](https://github.com/launchdarkly/python-ai-sdk/issues/320)) ([6a10959](https://github.com/launchdarkly/python-ai-sdk/commit/6a109593b91a7f806f31382605d5352de96808da))
* report cache tokens in offline eval generation event usage ([#355](https://github.com/launchdarkly/python-ai-sdk/issues/355)) ([5f65f22](https://github.com/launchdarkly/python-ai-sdk/commit/5f65f2222a42563bb036f78b56bbc55c2ef05813))
* **shadow-requests:** promote shadow requests to core config() ([#346](https://github.com/launchdarkly/python-ai-sdk/issues/346)) ([e6aa573](https://github.com/launchdarkly/python-ai-sdk/commit/e6aa573f2da86c3967c3e4369f7152cbad16edd3))


### Bug Fixes

* **client:** write tool span payloads as compact UTF-8 JSON ([#317](https://github.com/launchdarkly/python-ai-sdk/issues/317)) ([d9a40a4](https://github.com/launchdarkly/python-ai-sdk/commit/d9a40a4fa8f916adb5f6bdc1bf49ec955de20a3c))
* mark failed tool spans with error.type tool_error ([#319](https://github.com/launchdarkly/python-ai-sdk/issues/319)) ([ae10821](https://github.com/launchdarkly/python-ai-sdk/commit/ae108218d2ec7c1fa68b23e08a38173735076f09))

## [1.2.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-1.2.0...launchdarkly-ai-server-1.2.1) (2026-12-07)


### Experimental

* **shadow-requests:** send shadow events under $ld:ai-shadow:* keys ([a48604f](https://github.com/launchdarkly/python-ai-sdk/commit/a48604f55fb3855a4198d43c593c28ed7dd44add))


### Documentation

* fix the reconcile version and document dropped model parameters ([#332](https://github.com/launchdarkly/python-ai-sdk/issues/332)) ([2873c85](https://github.com/launchdarkly/python-ai-sdk/commit/2873c8542bbf4cadedecf91fcd3a31d91b6ccdce))

## [1.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-1.1.0...launchdarkly-ai-server-1.2.0) (2026-11-24)


### Experimental

* **shadow-requests:** run judges on shadow responses ([#302](https://github.com/launchdarkly/python-ai-sdk/issues/302)) ([1f74489](https://github.com/launchdarkly/python-ai-sdk/commit/1f744897defbc308b3a5941facf3543880cca259))


### Features

* **evaluations:** reconcile offline evaluations by key ([#277](https://github.com/launchdarkly/python-ai-sdk/issues/277)) ([6226f7b](https://github.com/launchdarkly/python-ai-sdk/commit/6226f7bb76d6f424e5d09ec6bf7ae75f1e70275b))


### Bug Fixes

* **evaluations:** retry the reconcile PATCH on transient failures ([#305](https://github.com/launchdarkly/python-ai-sdk/issues/305)) ([a7c3718](https://github.com/launchdarkly/python-ai-sdk/commit/a7c371888c7832be9c85148be7cbb0d4991c64e2))
* **langchain:** write aws.bedrock as the Bedrock provider name ([#297](https://github.com/launchdarkly/python-ai-sdk/issues/297)) ([f5a9852](https://github.com/launchdarkly/python-ai-sdk/commit/f5a98523ec0c44a5231e8d896e2d6b08039ddc9c))

## [1.1.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-1.0.0...launchdarkly-ai-server-1.1.0) (2026-11-12)


### Experimental

* **shadow-requests:** add experimental shadow_config wrapper ([#250](https://github.com/launchdarkly/python-ai-sdk/issues/250)) ([8b81491](https://github.com/launchdarkly/python-ai-sdk/commit/8b81491b46dfbbfce132f98cdb49320281ff2d3c))


### Features

* add max_retries to the messages handler factories ([#214](https://github.com/launchdarkly/python-ai-sdk/issues/214)) ([c08aea8](https://github.com/launchdarkly/python-ai-sdk/commit/c08aea84a6ef4558e6b943f4a302496f7f24d898))
* **evaluations:** `Judge` and `Scorer` default `pass_rate_threshold` to 0.95 again, so a run where some rows fail can now pass; set it to 1.0 to require every row to pass ([c128c98](https://github.com/launchdarkly/python-ai-sdk/commit/c128c98366ddca7a6621e9489e3c565c1e52e820))
* **evaluations:** return tool errors to the model and mark eval spans for viewers ([#271](https://github.com/launchdarkly/python-ai-sdk/issues/271)) ([2ebda1d](https://github.com/launchdarkly/python-ai-sdk/commit/2ebda1d1ab949b4a2d9b2b0d1c366adffe4f738a))
* **evaluations:** return verdicts for evaluations from code ([c128c98](https://github.com/launchdarkly/python-ai-sdk/commit/c128c98366ddca7a6621e9489e3c565c1e52e820))


### Bug Fixes

* **client:** add Bedrock inference-profile prefix helpers for handler model ids ([#281](https://github.com/launchdarkly/python-ai-sdk/issues/281)) ([2740beb](https://github.com/launchdarkly/python-ai-sdk/commit/2740beb71e92b62d581a97e6be708e9b39104f8b))
* **client:** concurrent first init_client calls share one attempt ([#255](https://github.com/launchdarkly/python-ai-sdk/issues/255)) ([b97b385](https://github.com/launchdarkly/python-ai-sdk/commit/b97b3850ade7693a45b7687fae221c170355af99))
* **tools:** hand each handler only the tools its config attaches ([#279](https://github.com/launchdarkly/python-ai-sdk/issues/279)) ([4c786ef](https://github.com/launchdarkly/python-ai-sdk/commit/4c786eff17bbf48720b2fcdc35c0ae13871cfcb1))

## [1.0.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-0.5.0...launchdarkly-ai-server-1.0.0) (2026-10-30)


### ⚠ BREAKING CHANGES

* **client:** init_client raises when the LaunchDarkly client did not initialize ([#254](https://github.com/launchdarkly/python-ai-sdk/issues/254))
* **evaluations:** route generation and judges to a scoped wildcard handler only for its named providers, and accept two scoped wildcards of one mode when their lists differ
* **AIC-3439:** let wildcard handlers accept only named providers
* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218))
* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234))
* **evaluations:** promote Evaluations from Code to core ([#235](https://github.com/launchdarkly/python-ai-sdk/issues/235))
* **client:** capture conversation content by default ([#213](https://github.com/launchdarkly/python-ai-sdk/issues/213))
* **evaluations:** remove default pass rate threshold ([#238](https://github.com/launchdarkly/python-ai-sdk/issues/238))
* **evaluations:** set default pass rate threshold ([#226](https://github.com/launchdarkly/python-ai-sdk/issues/226))
* **client:** spans carry launchdarkly.project_id instead of highlight.project_id
* **AIC-3687:** rename create_openai_agent_handler to create_openai_agents_handler ([#225](https://github.com/launchdarkly/python-ai-sdk/issues/225))
* **skills:** rename FDv2SkillStore to LaunchDarklySkillStore ([#223](https://github.com/launchdarkly/python-ai-sdk/issues/223))

### Features

* **AIC-3439:** let wildcard handlers accept only named providers ([454a4de](https://github.com/launchdarkly/python-ai-sdk/commit/454a4debec8e8d9b3d71f6affe070a7a8e446ddc))
* **AIC-3687:** rename create_openai_agent_handler to create_openai_agents_handler ([#225](https://github.com/launchdarkly/python-ai-sdk/issues/225)) ([a7cdbc0](https://github.com/launchdarkly/python-ai-sdk/commit/a7cdbc03eaf21fd632583ff80ffe2009d2c2845d))
* **client:** add result variant and value to the feature_flag span event ([#240](https://github.com/launchdarkly/python-ai-sdk/issues/240)) ([040d487](https://github.com/launchdarkly/python-ai-sdk/commit/040d487b49f159ddf3ab1a7dcc44d2b74baa7197))
* **client:** capture conversation content by default ([#213](https://github.com/launchdarkly/python-ai-sdk/issues/213)) ([77a7cf5](https://github.com/launchdarkly/python-ai-sdk/commit/77a7cf5a88be6dbfff66ea94e0e99780b2cd03df))
* **client:** point judge spans at the run they graded ([#253](https://github.com/launchdarkly/python-ai-sdk/issues/253)) ([863d423](https://github.com/launchdarkly/python-ai-sdk/commit/863d42352f5eea640a449e7d7f7f5f1582fae662))
* **evaluations:** promote Evaluations from Code to core ([#235](https://github.com/launchdarkly/python-ai-sdk/issues/235)) ([0bc43a5](https://github.com/launchdarkly/python-ai-sdk/commit/0bc43a5e4ff890e2450a040f9e4481087a49a42c))
* **evaluations:** remove default pass rate threshold ([#238](https://github.com/launchdarkly/python-ai-sdk/issues/238)) ([882d099](https://github.com/launchdarkly/python-ai-sdk/commit/882d099e307c7d95358717395e4f4384f0d00642))
* **evaluations:** route generation and judges to a scoped wildcard handler only for its named providers, and accept two scoped wildcards of one mode when their lists differ ([454a4de](https://github.com/launchdarkly/python-ai-sdk/commit/454a4debec8e8d9b3d71f6affe070a7a8e446ddc))
* **evaluations:** set default pass rate threshold ([#226](https://github.com/launchdarkly/python-ai-sdk/issues/226)) ([7ee368c](https://github.com/launchdarkly/python-ai-sdk/commit/7ee368c24d71a40c2be71c9e24f6ce31623f1696))
* **skills:** rename FDv2SkillStore to LaunchDarklySkillStore ([#223](https://github.com/launchdarkly/python-ai-sdk/issues/223)) ([11f2c0b](https://github.com/launchdarkly/python-ai-sdk/commit/11f2c0bbb21934bdc79db64e9bb6409870bf2ba4))


### Bug Fixes

* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234)) ([88e57e6](https://github.com/launchdarkly/python-ai-sdk/commit/88e57e627d0b01b6fe89961e75d9efe08a3d9fdb))
* **AIC-3573:** never send a NativeTool to the model as a function tool ([#248](https://github.com/launchdarkly/python-ai-sdk/issues/248)) ([73caeae](https://github.com/launchdarkly/python-ai-sdk/commit/73caeae69c1eda516e3ae3e144878f2b517e5f61))
* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218)) ([5860b40](https://github.com/launchdarkly/python-ai-sdk/commit/5860b40078f69febc522680ec76519c25274a606))
* **AIC-3601:** stop graph routing text inviting a router to answer for its target ([#230](https://github.com/launchdarkly/python-ai-sdk/issues/230)) ([27b8d09](https://github.com/launchdarkly/python-ai-sdk/commit/27b8d0971e6e99484c278412fb3dcc2922fcb1a5))
* **client:** init_client raises when the LaunchDarkly client did not initialize ([#254](https://github.com/launchdarkly/python-ai-sdk/issues/254)) ([6e66c00](https://github.com/launchdarkly/python-ai-sdk/commit/6e66c00feca982fb23661a04eb4783d7eebbbc67))
* **client:** stamp launchdarkly.project_id on the telemetry resource ([#229](https://github.com/launchdarkly/python-ai-sdk/issues/229)) ([5347558](https://github.com/launchdarkly/python-ai-sdk/commit/5347558ce16f534311f1bbdc4ffdff67d47707cf))
* **evaluations:** copy inline tool schemas and name both sources on a key collision ([#227](https://github.com/launchdarkly/python-ai-sdk/issues/227)) ([bfbdd4c](https://github.com/launchdarkly/python-ai-sdk/commit/bfbdd4c29c454927789bc7f0182edf38980d753b))
* **evaluations:** send criterion errors as errorMessage and skip criteria for rows that did not generate ([#228](https://github.com/launchdarkly/python-ai-sdk/issues/228)) ([8b05b56](https://github.com/launchdarkly/python-ai-sdk/commit/8b05b56e7ce049b4fe1e6b7b3e84861f66c97b11))
* **graph:** report a node's own judge scores on its node_done stream event ([#236](https://github.com/launchdarkly/python-ai-sdk/issues/236)) ([2f3f9ee](https://github.com/launchdarkly/python-ai-sdk/commit/2f3f9eef019ad8984861154b4a68d7e301399a9a))


### Documentation

* **AIC-3692:** say which project id attribute the telemetry resource carries ([#239](https://github.com/launchdarkly/python-ai-sdk/issues/239)) ([64eff43](https://github.com/launchdarkly/python-ai-sdk/commit/64eff43b65f9090838499c364c3f1b282f08454d))
* state that Agent Skills and Evaluations from Code need 1.0.0 ([#191](https://github.com/launchdarkly/python-ai-sdk/issues/191)) ([fe3ef08](https://github.com/launchdarkly/python-ai-sdk/commit/fe3ef0886b231bd7aa06e3c274174ec84a5f29f4))

## [0.5.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-0.4.0...launchdarkly-ai-server-0.5.0) (2026-10-27)


### ⚠ BREAKING CHANGES

* **skills:** promote Agent Skills to core ([#210](https://github.com/launchdarkly/python-ai-sdk/issues/210))
* handlers now forward the AI Config's model parameters to the provider, limited to each handler's list in TESTING.md 1.12. Configs that set parameters which used to be ignored now take effect.

### Experimental

* **evaluations:** export each offline row as one trace ([#170](https://github.com/launchdarkly/python-ai-sdk/issues/170)) ([fc241df](https://github.com/launchdarkly/python-ai-sdk/commit/fc241df8220043f072fd6eb19d97c6a3605860b1))
* **evaluations:** normalize text behaviors ([7cee8c8](https://github.com/launchdarkly/python-ai-sdk/commit/7cee8c8667ecfa2ec4b939accbcb1c633071e81a))


### Features

* **skills:** export the Claude Agents skills handler from the package root ([#217](https://github.com/launchdarkly/python-ai-sdk/issues/217)) ([5d46dbb](https://github.com/launchdarkly/python-ai-sdk/commit/5d46dbbf55a3c008a28dfa72345dd9d542d00603))
* **skills:** promote Agent Skills to core ([#210](https://github.com/launchdarkly/python-ai-sdk/issues/210)) ([715815f](https://github.com/launchdarkly/python-ai-sdk/commit/715815fb37b1fd3f5a537bbd5b3a6237b90fc9fb))


### Bug Fixes

* **client:** show a judge an output of 0 or false, and render non-string values as JSON ([7cee8c8](https://github.com/launchdarkly/python-ai-sdk/commit/7cee8c8667ecfa2ec4b939accbcb1c633071e81a))
* **client:** strip whitespace from LD_BASE_URI, LD_STREAM_URI and LD_EVENTS_URI in init_client ([1629123](https://github.com/launchdarkly/python-ai-sdk/commit/16291234427b487e35c8a7fb4eba2884bd9876d2))
* **judges:** a judge config's outputFormat must not reach the provider ([#86](https://github.com/launchdarkly/python-ai-sdk/issues/86)) ([d8b893d](https://github.com/launchdarkly/python-ai-sdk/commit/d8b893d003bdad7f060c9a73acb74eb1d1e1f4c7))
* pass AI Config model parameters through to every provider handler ([#107](https://github.com/launchdarkly/python-ai-sdk/issues/107)) ([e3afb3f](https://github.com/launchdarkly/python-ai-sdk/commit/e3afb3f2c19ebf7085f84e94cd5a53f2bbe929ae))
* **skills:** coalesce a watcher's debounce window into one reconcile ([#215](https://github.com/launchdarkly/python-ai-sdk/issues/215)) ([b214bbd](https://github.com/launchdarkly/python-ai-sdk/commit/b214bbdb69eaf522fedaa66e777fa2bb3fcb0d52))
* **skills:** default FDv2SkillStore endpoints from LD_BASE_URI and LD_STREAM_URI ([1629123](https://github.com/launchdarkly/python-ai-sdk/commit/16291234427b487e35c8a7fb4eba2884bd9876d2))

## [0.4.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-0.3.0...launchdarkly-ai-server-0.4.0) (2026-10-23)


### ⚠ BREAKING CHANGES

* **evaluations:** keep the management API client internal ([#202](https://github.com/launchdarkly/python-ai-sdk/issues/202))
* **evaluations:** rename base uri to match spec ([#199](https://github.com/launchdarkly/python-ai-sdk/issues/199))
* **evaluations:** add test proving harness edge case matches spec ([#200](https://github.com/launchdarkly/python-ai-sdk/issues/200))
* **evaluations:** route handlers by provider and mode
* **evaluations:** mark evaluations from code as experimental ([#157](https://github.com/launchdarkly/python-ai-sdk/issues/157))

### Experimental

* **evaluations:** add test proving harness edge case matches spec ([#200](https://github.com/launchdarkly/python-ai-sdk/issues/200)) ([fa7162e](https://github.com/launchdarkly/python-ai-sdk/commit/fa7162ec3b690ec7800106f5be71398d7c84f49f))
* **evaluations:** keep the management API client internal ([#202](https://github.com/launchdarkly/python-ai-sdk/issues/202)) ([17270ed](https://github.com/launchdarkly/python-ai-sdk/commit/17270ed9aa3e3000badd3d92d4011b916fad8f04))
* **evaluations:** mark evaluations from code as experimental ([#157](https://github.com/launchdarkly/python-ai-sdk/issues/157)) ([1389765](https://github.com/launchdarkly/python-ai-sdk/commit/138976570f6893ffae82aa909a79803d142d566c))
* **evaluations:** rename base uri to match spec ([#199](https://github.com/launchdarkly/python-ai-sdk/issues/199)) ([7d93f9c](https://github.com/launchdarkly/python-ai-sdk/commit/7d93f9c64d708950d83d86f9dfb89f553538d66f))
* **evaluations:** route handlers by provider and mode ([f62591f](https://github.com/launchdarkly/python-ai-sdk/commit/f62591f9a057d5f9f1ebeabde30b83065020abc7))
* **evaluations:** Set JSON as standard for output to pass to judge ([#203](https://github.com/launchdarkly/python-ai-sdk/issues/203)) ([ffc728b](https://github.com/launchdarkly/python-ai-sdk/commit/ffc728be95370cca7793cacdb1ead0231334bd5d))
* **skills:** Correct the HTTP 403 advice now that server-side FDv2 is available to every account ([#178](https://github.com/launchdarkly/python-ai-sdk/issues/178)) ([b17e322](https://github.com/launchdarkly/python-ai-sdk/commit/b17e3220d6576c54ba4ebc7d46f82236557dc8e5))


### Features

* **agui:** add a shared reader for handler streams ([#164](https://github.com/launchdarkly/python-ai-sdk/issues/164)) ([fc08dd5](https://github.com/launchdarkly/python-ai-sdk/commit/fc08dd5ce7ab6848934b57718e84dbd2ef2a9510))
* **AIC-3534:** add a TypeSafe Jev judge handler ([#149](https://github.com/launchdarkly/python-ai-sdk/issues/149)) ([1b41ea4](https://github.com/launchdarkly/python-ai-sdk/commit/1b41ea40a13580a5024b3d478e59effcdaf3e9db))
* **client:** add configure for SDK defaults ([#158](https://github.com/launchdarkly/python-ai-sdk/issues/158)) ([3736767](https://github.com/launchdarkly/python-ai-sdk/commit/373676797cd810c04548a7c0da32b8ea5f7c02c2))
* **langchain:** emit AG-UI text and tool events ([#163](https://github.com/launchdarkly/python-ai-sdk/issues/163)) ([ab5e9e1](https://github.com/launchdarkly/python-ai-sdk/commit/ab5e9e172fd33d26a15c26e84a75b01df31ea54c))
* **openai:** emit AG-UI text and tool events ([#161](https://github.com/launchdarkly/python-ai-sdk/issues/161)) ([2b1b2d4](https://github.com/launchdarkly/python-ai-sdk/commit/2b1b2d4184959afcb444effa0e92f6ca8703c93d))


### Bug Fixes

* **AIC-3570:** re-resolve graph flags on every invoke and stream ([#187](https://github.com/launchdarkly/python-ai-sdk/issues/187)) ([8fdc4d4](https://github.com/launchdarkly/python-ai-sdk/commit/8fdc4d4955bda03ada17c38b72e952a3b8a65a4a))
* **AIC-3571:** visit every child before its parent in reverse_traverse ([#189](https://github.com/launchdarkly/python-ai-sdk/issues/189)) ([87c73d9](https://github.com/launchdarkly/python-ai-sdk/commit/87c73d9857ced5b916753f80caa943f43e3b31ff))
* **AIC-3572:** treat a variation without _ldMeta.enabled as disabled ([#184](https://github.com/launchdarkly/python-ai-sdk/issues/184)) ([7a0d260](https://github.com/launchdarkly/python-ai-sdk/commit/7a0d260c5f5bb65360d2332ac6d74ed21309767f))
* **AIC-3574:** build the LaunchDarkly client off the event loop ([#185](https://github.com/launchdarkly/python-ai-sdk/issues/185)) ([bf03b6c](https://github.com/launchdarkly/python-ai-sdk/commit/bf03b6c1320c26854e51aef3d02784678d81d1f5))
* **AIC-3576:** record deferred judge scores under the evaluated config ([#190](https://github.com/launchdarkly/python-ai-sdk/issues/190)) ([354d3f1](https://github.com/launchdarkly/python-ai-sdk/commit/354d3f162b5d8e6623c2fdaaad106f711ffd5895))
* **AIC-3577:** send object tool results to the model as JSON ([#188](https://github.com/launchdarkly/python-ai-sdk/issues/188)) ([dead4bd](https://github.com/launchdarkly/python-ai-sdk/commit/dead4bdce43a1e68416a148073058da81030ab73))
* **AIC-3596:** name the [otel] extra in the missing-OTel warning ([#186](https://github.com/launchdarkly/python-ai-sdk/issues/186)) ([90ce7bf](https://github.com/launchdarkly/python-ai-sdk/commit/90ce7bfcfd29a1a0ef77eb18b7ecccb851cb3bc3))
* **client:** match a handler's provides_for after normalizing its mode ([f62591f](https://github.com/launchdarkly/python-ai-sdk/commit/f62591f9a057d5f9f1ebeabde30b83065020abc7))
* give native graph spans their LaunchDarkly identity ([#121](https://github.com/launchdarkly/python-ai-sdk/issues/121)) ([e863b6d](https://github.com/launchdarkly/python-ai-sdk/commit/e863b6d140bcc52ef058e1df374d40116bbaf762))

## [0.3.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-0.2.4...launchdarkly-ai-server-0.3.0) (2026-10-09)


### ⚠ BREAKING CHANGES

* **evaluations:** take tools as a list of EvalTool, with inline definitions ([#105](https://github.com/launchdarkly/python-ai-sdk/issues/105))
* **evaluations:** rename Tool to EvalTool, freeze it, and make tools.get async
* **evaluations:** take tools as a list of Tool

### Experimental

* **evaluations:** let tools= override a variation's tools ([90b293c](https://github.com/launchdarkly/python-ai-sdk/commit/90b293c17b461c5459dfbd9b7d5e6a9a288d6a89))
* **evaluations:** Model resolution for remote AI config fetch ([#147](https://github.com/launchdarkly/python-ai-sdk/issues/147)) ([0b4df05](https://github.com/launchdarkly/python-ai-sdk/commit/0b4df05e6d4b5883b44c90c291644cbbf9c53140))
* **evaluations:** rename Tool to EvalTool, freeze it, and make tools.get async ([4b8a819](https://github.com/launchdarkly/python-ai-sdk/commit/4b8a81936b9345048be7c05cd9842e07a32a421d))
* **evaluations:** take tools as a list of EvalTool, with inline definitions ([#105](https://github.com/launchdarkly/python-ai-sdk/issues/105)) ([cad1547](https://github.com/launchdarkly/python-ai-sdk/commit/cad1547154270695c0e9a8673a4daa12a8161a35))
* **evaluations:** take tools as a list of Tool ([0a92b13](https://github.com/launchdarkly/python-ai-sdk/commit/0a92b13a75869361c28a6efb5cf6b94bfdb5907c))
* **skills:** add experimental Agent Skills under `launchdarkly_ai_server.experimental.skills` ([dfb519c](https://github.com/launchdarkly/python-ai-sdk/commit/dfb519ce3ef4514af992c4bd4dddd8adc8f6aeef))


### Features

* **AIC-3495:** record which public helpers an application calls ([#145](https://github.com/launchdarkly/python-ai-sdk/issues/145)) ([19d2c2b](https://github.com/launchdarkly/python-ai-sdk/commit/19d2c2baf35440af57ed57f12f0413e524de27fa))
* **client:** warn about unrecognized `init_client` options instead of ignoring them silently ([dfb519c](https://github.com/launchdarkly/python-ai-sdk/commit/dfb519ce3ef4514af992c4bd4dddd8adc8f6aeef))


### Bug Fixes

* **client:** `init_client` adopts a client only after telemetry setup succeeds, and closes a client it built when setup fails ([dfb519c](https://github.com/launchdarkly/python-ai-sdk/commit/dfb519ce3ef4514af992c4bd4dddd8adc8f6aeef))
* **client:** `shutdown()` releases the global OpenTelemetry tracer provider the SDK registered, so a later `init_client` exports spans again ([dfb519c](https://github.com/launchdarkly/python-ai-sdk/commit/dfb519ce3ef4514af992c4bd4dddd8adc8f6aeef))


### Documentation

* **evaluations:** call the credential an API key, not a token ([7a238e5](https://github.com/launchdarkly/python-ai-sdk/commit/7a238e573f3aaeed62963ccd4338ffb14c9ca573))

## [0.2.4](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-0.2.3...launchdarkly-ai-server-0.2.4) (2026-09-30)


### Features

* **AIC-3210:** support graph().stream() in the Python AI SDK ([#104](https://github.com/launchdarkly/python-ai-sdk/issues/104)) ([25a345a](https://github.com/launchdarkly/python-ai-sdk/commit/25a345a7a07f2160d242320fa849abc6b9de3553))
* **AIC-3211:** record each graph node as its own tracking event ([#114](https://github.com/launchdarkly/python-ai-sdk/issues/114)) ([c3c439e](https://github.com/launchdarkly/python-ai-sdk/commit/c3c439ede989ea98c43d238b80467351c5920c56))
* **AIC-3449:** refactor AI Config reference into a dataclass ([#113](https://github.com/launchdarkly/python-ai-sdk/issues/113)) ([3ac06b4](https://github.com/launchdarkly/python-ai-sdk/commit/3ac06b474c6adee9784e3e551f47d7101cb58178))
* **AIC-3449:** Support pulling in configs for evals from code ([#108](https://github.com/launchdarkly/python-ai-sdk/issues/108)) ([fa374e2](https://github.com/launchdarkly/python-ai-sdk/commit/fa374e28c0f8b022c9791c6c31d9870c9625fba3))
* **evaluations:** preserve the tool trajectory for judges ([#89](https://github.com/launchdarkly/python-ai-sdk/issues/89)) ([bcaa8c8](https://github.com/launchdarkly/python-ai-sdk/commit/bcaa8c80ae3859e332ddf391e867d9beed42a0f6))


### Bug Fixes

* **graph:** rename the graph span back to launchdarkly.graph, thread trajectory into stream judges ([79c9eeb](https://github.com/launchdarkly/python-ai-sdk/commit/79c9eeb2401c392008b95660ebcfa7e4c3039073))
* **judges:** bound recorded values in memory, and show config's full tool catalog ([25fafef](https://github.com/launchdarkly/python-ai-sdk/commit/25fafefe47ffbbe6dc7a3c351e694a2b990a7fe5))
* **judges:** exclude native tools from the config's available-tool list ([245a0a5](https://github.com/launchdarkly/python-ai-sdk/commit/245a0a58584ebe6202409d033e53c05502655f1e))
* **judges:** keep trajectory recording total and observational ([57386b6](https://github.com/launchdarkly/python-ai-sdk/commit/57386b617686dfdd3e8a8210e47d18d8b3d0164c))

## [0.2.3](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-0.2.2...launchdarkly-ai-server-0.2.3) (2026-09-21)


### Features

* **AIC-3106:** add multimodal history support to graph().invoke() ([#26](https://github.com/launchdarkly/python-ai-sdk/issues/26)) ([c91132d](https://github.com/launchdarkly/python-ai-sdk/commit/c91132de81f846326457c6d397be609b7a510e35))
* **client:** stamp modelKey and modelVersion from _ldMeta on tracking events ([ef103d3](https://github.com/launchdarkly/python-ai-sdk/commit/ef103d313cdf65b1bce2f30782f5825a6b63df18))
* **client:** stamp modelKey and modelVersion from _ldMeta on tracking events ([#97](https://github.com/launchdarkly/python-ai-sdk/issues/97)) ([4e6998a](https://github.com/launchdarkly/python-ai-sdk/commit/4e6998ae720d96706a4563031af58f9d794565d9))
* **evaluations:** add LD judge event support ([#63](https://github.com/launchdarkly/python-ai-sdk/issues/63)) ([ce61644](https://github.com/launchdarkly/python-ai-sdk/commit/ce616444ba39ba3c1fc4954410357ccf744d4bf9))


### Bug Fixes

* **client:** harden model stamps and keep judge results from inheriting parent model identity ([5d1e678](https://github.com/launchdarkly/python-ai-sdk/commit/5d1e6787748bb8b8119ca2e7631bbabf1689a547))
* **client:** only stamp a non-empty string modelKey ([8424452](https://github.com/launchdarkly/python-ai-sdk/commit/842445207b1d8031b6976e77147236ee4f2f398e))
* **evaluations:** dedup criteria case-insensitively, matching the API ([4126d7b](https://github.com/launchdarkly/python-ai-sdk/commit/4126d7b8bc33adf848663ea1789ff7a36abff37b))
* **evaluations:** offline judge message_history must carry FORMATTING_INSTRUCTIONS ([0b81f4e](https://github.com/launchdarkly/python-ai-sdk/commit/0b81f4e3c6eda8ed84888d376f8c86d9eb522d93))
* **evaluations:** prefer an exact-provider judge handler over a wildcard ([c61b3a5](https://github.com/launchdarkly/python-ai-sdk/commit/c61b3a545b48265c7942f1344307b883fdd5ffef))
* **evaluations:** route judge configs to a compatible handler ([1a5e099](https://github.com/launchdarkly/python-ai-sdk/commit/1a5e0999c3b772d377110c4fa93c2494b6a9041f))
* extract LangChain content-block text and apply model parameters after eval ([#80](https://github.com/launchdarkly/python-ai-sdk/issues/80)) ([a4e1aad](https://github.com/launchdarkly/python-ai-sdk/commit/a4e1aade8adea9f9dcf18c38b374d2de089a7cc1))
* **graph:** prefer node tools before synthetic handoff routing ([#90](https://github.com/launchdarkly/python-ai-sdk/issues/90)) ([f830b2c](https://github.com/launchdarkly/python-ai-sdk/commit/f830b2c99c96c5de00750d82087bedbfe087ad40))


### Documentation

* **evaluations:** document criteria, judge handlers, and scoring policy ([5f5a626](https://github.com/launchdarkly/python-ai-sdk/commit/5f5a626a2406774010485a070546ab27cc5d86fb))
* **evaluations:** use a customer-style judge key in examples ([ceca049](https://github.com/launchdarkly/python-ai-sdk/commit/ceca049617b1cac362789aafbe7465759aed0762))
* remove the internal staging host from a public repo ([00b8dba](https://github.com/launchdarkly/python-ai-sdk/commit/00b8dba7d7fe2d5997a7f61f23eb240f77823042))
* remove the internal staging host from a public repo ([#96](https://github.com/launchdarkly/python-ai-sdk/issues/96)) ([1ad638d](https://github.com/launchdarkly/python-ai-sdk/commit/1ad638d208d7185a83900cfd3de1ae6c817eb451))
* replace stale launchdarkly-ai package name with launchdarkly-ai-python ([#40](https://github.com/launchdarkly/python-ai-sdk/issues/40)) ([3256db7](https://github.com/launchdarkly/python-ai-sdk/commit/3256db77a8f3e54c08635ea3a8157e60e5aa0f8b))

## [0.2.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-0.2.1...launchdarkly-ai-server-0.2.2) (2026-09-08)


### Bug Fixes

* document docs link in package docstrings ([#76](https://github.com/launchdarkly/python-ai-sdk/issues/76)) ([b75366d](https://github.com/launchdarkly/python-ai-sdk/commit/b75366df3a740753d45995f93d649d46e1ddf6b7))

## [0.2.1](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-0.2.0...launchdarkly-ai-server-0.2.1) (2026-09-08)


### Bug Fixes

* pin hatchling build backend to a metadata-compatible range ([#73](https://github.com/launchdarkly/python-ai-sdk/issues/73)) ([1f293a6](https://github.com/launchdarkly/python-ai-sdk/commit/1f293a60a772de1f7c7b3f05caba0c0b22c5591e))

## [0.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-0.1.3...launchdarkly-ai-server-0.2.0) (2026-09-08)


### ⚠ BREAKING CHANGES

* **client:** once the handlers move onto this layer, prompt and completion content will be absent from spans unless the caller passes capture_content=True. Anyone reading gen_ai.prompt.0.content today will need to opt in.

### Features

* add evaluations module scaffold, credentials, LD API client, result types ([80fd4e4](https://github.com/launchdarkly/python-ai-sdk/commit/80fd4e46351a4640970d53212eac62579a61ff66))
* **AIC-3230:** emit evaluation context identity ([#65](https://github.com/launchdarkly/python-ai-sdk/issues/65)) ([ca30e83](https://github.com/launchdarkly/python-ai-sdk/commit/ca30e835ae758c084a85ae39e4301be4b1d73643))
* **client:** cache-aware token accounting and a reusable span lifecycle ([f54ef59](https://github.com/launchdarkly/python-ai-sdk/commit/f54ef596c8d5c8dea5bdb555af49538e9da7b0cd))
* **client:** end spans a cancelled run would otherwise strand ([dff27f6](https://github.com/launchdarkly/python-ai-sdk/commit/dff27f60915f6ea6fb24e0351c9eb5faec83ff27))
* **client:** put conversation content on spans behind an opt-in flag ([2bb8310](https://github.com/launchdarkly/python-ai-sdk/commit/2bb8310bad322ebf9915c2214b8e7ca367d5878b))
* **client:** tell a cancelled stream apart from an abandoned one ([14ed066](https://github.com/launchdarkly/python-ai-sdk/commit/14ed0668708bac31f110451cdf25d748e4076063))
* emit $ld:ai:sdk:info event per AI package ([#62](https://github.com/launchdarkly/python-ai-sdk/issues/62)) ([65136a3](https://github.com/launchdarkly/python-ai-sdk/commit/65136a3aa07d1245b28c38a7f38946a3c75a4516))
* emit conversation id and judge evals ([1b0f5bd](https://github.com/launchdarkly/python-ai-sdk/commit/1b0f5bd926e2f0583d330f313b2af35cba1128f5))
* emit evaluation context identity on feature_flag spans ([97528e3](https://github.com/launchdarkly/python-ai-sdk/commit/97528e35d94bdc3cba621d2ffeb057b4f7eab60a))
* emit gen_ai.conversation.id ([#42](https://github.com/launchdarkly/python-ai-sdk/issues/42)) ([c372e56](https://github.com/launchdarkly/python-ai-sdk/commit/c372e56df9ff0e32f6a6196a35cc8fc909daba01))
* **evaluations:** configure run link UI base ([4cbcbd6](https://github.com/launchdarkly/python-ai-sdk/commit/4cbcbd66e2dd4eed0be931924ee7246d430474df))
* **evaluations:** emit generation events ([311b012](https://github.com/launchdarkly/python-ai-sdk/commit/311b012937a8d4862165ee35b038597df6c7badb))
* **evaluations:** event-based offline evaluations runner ([#39](https://github.com/launchdarkly/python-ai-sdk/issues/39)) ([4239739](https://github.com/launchdarkly/python-ai-sdk/commit/4239739fc8fd62bfac7113c9d7778e4146a8bb28))
* **evaluations:** make summary poll interval and timeout configurable per run ([cd84352](https://github.com/launchdarkly/python-ai-sdk/commit/cd843522fcf0e233e0b9cb548cb06e5c880ade57))
* **evaluations:** print event emission timestamps ([0079289](https://github.com/launchdarkly/python-ai-sdk/commit/00792895517c7442f3c17d0591af22d49992112a))
* **evaluations:** require an SDK key and fail fast when it is missing ([a1ba71e](https://github.com/launchdarkly/python-ai-sdk/commit/a1ba71edb5c8c027cfe7d978b100c4cd848a60c9))
* gate evaluation generation result ingest ([0ea442f](https://github.com/launchdarkly/python-ai-sdk/commit/0ea442f96b6de6963916419bd8b4ce767f2314c8))
* gate the judge explanation on capture_content ([8a66365](https://github.com/launchdarkly/python-ai-sdk/commit/8a66365059386b637d43c96c56b659867decb047))
* record judge scores as gen_ai.evaluation.result ([2604816](https://github.com/launchdarkly/python-ai-sdk/commit/26048166736941e59cff13197b61a74611ae39c3))
* record judge scores as gen_ai.evaluation.result ([#43](https://github.com/launchdarkly/python-ai-sdk/issues/43)) ([7c8b0c9](https://github.com/launchdarkly/python-ai-sdk/commit/7c8b0c9820655c4a909366ad05d20c78050c4d17))
* run client-side evaluations from the SDK ([50fee37](https://github.com/launchdarkly/python-ai-sdk/commit/50fee37c88b2bc207544bd7a28bf3d4d00a34875))


### Bug Fixes

* **AIC-3230:** align user context canonical identity ([68a5c2b](https://github.com/launchdarkly/python-ai-sdk/commit/68a5c2b01a1cc64cb33e7cdc1e463c29ac4a41d6))
* align evaluations with staging dataset and run APIs ([28f8eb1](https://github.com/launchdarkly/python-ai-sdk/commit/28f8eb19770adcff0d856368f53d7b731298fc02))
* bind conversation id at stream() call time ([bda8393](https://github.com/launchdarkly/python-ai-sdk/commit/bda839312c7372bb55ad13bb92b0e3a0a6618738))
* **client:** a tool that returned nothing does not return null ([eb61eb2](https://github.com/launchdarkly/python-ai-sdk/commit/eb61eb2000d51fb8dd523eab6f7cfbaeafb1db99))
* **client:** carry the cache breakdown into the public UsageDict ([c60fa7c](https://github.com/launchdarkly/python-ai-sdk/commit/c60fa7c6ade65542cbbbaefd440eca13e56088a4))
* **client:** guard the fourth content writer, and assert the family rule ([d637b95](https://github.com/launchdarkly/python-ai-sdk/commit/d637b955290f0c9c671af62774018a8cb343e454))
* **client:** keep the plain text a LangChain message holds in a list ([c11adca](https://github.com/launchdarkly/python-ai-sdk/commit/c11adca31cfe9a165441dca992496b10ab28a501))
* **client:** make end_span_once a no-op on a None span ([a1772c1](https://github.com/launchdarkly/python-ai-sdk/commit/a1772c1a59c4f45e322d9805986ad494c2ef5bcc))
* **client:** read a LangChain ChatMessage's own speaker ([d56103a](https://github.com/launchdarkly/python-ai-sdk/commit/d56103a615b7d6e4c93004209d257e3fe5771fa0))
* **client:** read a LangChain message's role from the field, not only the method ([641f8e1](https://github.com/launchdarkly/python-ai-sdk/commit/641f8e194cfaf705e38cdd8820f4f9d90f8e1110))
* **client:** stop the content carriers disagreeing, and stop them crashing ([b32d3fc](https://github.com/launchdarkly/python-ai-sdk/commit/b32d3fc7116abd35e9db090668962365c21fd932))
* delay only LaunchDarkly invoke_agent spans during judge evals ([af5a92c](https://github.com/launchdarkly/python-ai-sdk/commit/af5a92c27e6bc34d16c0b630cf5c21ecf9107d8a))
* **evaluations:** accept a BYOC client without an SDK key and reject NaN poll values ([ab5a4e5](https://github.com/launchdarkly/python-ai-sdk/commit/ab5a4e5d9cb6d29b189f3efde6cea1f0336ba0b4))
* **evaluations:** avoid replaying non-idempotent POSTs and blocking the event loop ([485dc85](https://github.com/launchdarkly/python-ai-sdk/commit/485dc85ee0eb1d4a6caf9f614716824e04c680de))
* **evaluations:** derive result from summary ([a7acc68](https://github.com/launchdarkly/python-ai-sdk/commit/a7acc68cef558e03d580382f5fe7597e613da157))
* **evaluations:** emit direct generation output ([b98b643](https://github.com/launchdarkly/python-ai-sdk/commit/b98b6434f41cbfb4d9d2b4a6d6d78cf099ec4a01))
* **evaluations:** flatten generation event payload ([a0254d0](https://github.com/launchdarkly/python-ai-sdk/commit/a0254d0a9c8d0ffe378c4eb042397965c2b7f8e1))
* **evaluations:** include evaluation run event ID ([8cae0e4](https://github.com/launchdarkly/python-ai-sdk/commit/8cae0e4b092c475dab61481659cb21102c3e956d))
* **evaluations:** nest generation usage tokens ([c88e9ae](https://github.com/launchdarkly/python-ai-sdk/commit/c88e9aee533caeb36caeca1a4ea5c2adce9bfa72))
* **evaluations:** poll run summary to terminal state ([75d3072](https://github.com/launchdarkly/python-ai-sdk/commit/75d3072b9343e87adeaf2ff861639093d579637c))
* **evaluations:** return pending summaries promptly ([ec3e290](https://github.com/launchdarkly/python-ai-sdk/commit/ec3e290ad606c2a7362e6c7b1aec57f82ee9d58c))
* **evaluations:** use API run source ([433273a](https://github.com/launchdarkly/python-ai-sdk/commit/433273aa71dc5c65714228f2e4cc2fbb0e15b2cf))
* return JudgeResult objects from inline judges ([c9e20a2](https://github.com/launchdarkly/python-ai-sdk/commit/c9e20a2fdb3cdea5763ef9c19928ddeca3c7ec7a))
* scope the processor, keep streaming parenting, accept a nullish id ([9794d36](https://github.com/launchdarkly/python-ai-sdk/commit/9794d367b80961f17aecea14f06188f32160f7e6))
* stop exporting judge reasoning, validate the score, freeze the end time ([8fa4f6f](https://github.com/launchdarkly/python-ai-sdk/commit/8fa4f6fd81543bce5a5aae2448f4eabdac3dce37))
* use tool keys in tool call telemetry ([841ba77](https://github.com/launchdarkly/python-ai-sdk/commit/841ba7792475f91a9335104d9cb1304ac8e17cfb))
* use tool keys in tool call telemetry ([#56](https://github.com/launchdarkly/python-ai-sdk/issues/56)) ([ae3130f](https://github.com/launchdarkly/python-ai-sdk/commit/ae3130f973d23e6f52bb9646fbf54c88671ebb11))


### Documentation

* describe the span tree the SDK now emits ([#37](https://github.com/launchdarkly/python-ai-sdk/issues/37)) ([6a82ef5](https://github.com/launchdarkly/python-ai-sdk/commit/6a82ef5d1fdbae2b1228f9325d960979bcf50881))

## [0.1.3](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-0.1.2...launchdarkly-ai-server-0.1.3) (2026-08-07)


### Bug Fixes

* update module docstrings across all packages ([1c53ea3](https://github.com/launchdarkly/python-ai-sdk/commit/1c53ea3c248c5d3b4f5a553ae71d9a6fa9144bcc))
* update module docstrings across all packages ([#24](https://github.com/launchdarkly/python-ai-sdk/issues/24)) ([3b5f82b](https://github.com/launchdarkly/python-ai-sdk/commit/3b5f82b7b65eee735fee5a49d28c8bd6a7feb3dc))

## [0.1.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-server-0.1.1...launchdarkly-ai-server-0.1.2) (2026-08-07)


### Features

* initial commit — LaunchDarkly AI SDK for Python ([0c74677](https://github.com/launchdarkly/python-ai-sdk/commit/0c7467797a86b3346631c1289941df0f6ac6595b))
* initial commit — LaunchDarkly AI SDK for Python ([#1](https://github.com/launchdarkly/python-ai-sdk/issues/1)) ([1cfbf42](https://github.com/launchdarkly/python-ai-sdk/commit/1cfbf4259aa3e75f4c30a0594636b889626eb6a6))


### Bug Fixes

* add module docstring to client package ([e27264b](https://github.com/launchdarkly/python-ai-sdk/commit/e27264b2980da7b8b78f17c112c6c54b3211435c))
* add module docstring to client package ([#18](https://github.com/launchdarkly/python-ai-sdk/issues/18)) ([34d314b](https://github.com/launchdarkly/python-ai-sdk/commit/34d314b5e658eb6cf6c3dfceeab361078be029fa))

## 0.1.0 (2026-07-31)


### Features

* initial commit — LaunchDarkly AI SDK for Python ([0c74677](https://github.com/launchdarkly/python-ai-sdk/commit/0c7467797a86b3346631c1289941df0f6ac6595b))
* initial commit — LaunchDarkly AI SDK for Python ([#1](https://github.com/launchdarkly/python-ai-sdk/issues/1)) ([1cfbf42](https://github.com/launchdarkly/python-ai-sdk/commit/1cfbf4259aa3e75f4c30a0594636b889626eb6a6))

## Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
