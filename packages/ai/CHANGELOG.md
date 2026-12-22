# Changelog

## [1.3.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-1.2.0...launchdarkly-ai-python-1.3.0) (2026-12-22)


### Features

* **code-defined:** resolve code-defined prompts and agents against AI Configs ([#348](https://github.com/launchdarkly/python-ai-sdk/issues/348)) ([7fe9545](https://github.com/launchdarkly/python-ai-sdk/commit/7fe9545cb4c7a94749d509e1f29f6a646c8160f9))


### Bug Fixes

* **code-defined:** raise the ai-server floor to 1.4.0 ([#367](https://github.com/launchdarkly/python-ai-sdk/issues/367)) ([d4e0c67](https://github.com/launchdarkly/python-ai-sdk/commit/d4e0c6783db978b402f2383ad66ffbb86d4b18dd))

## [1.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-1.1.0...launchdarkly-ai-python-1.2.0) (2026-12-17)


### Features

* **shadow-requests:** promote shadow requests to core config() ([#346](https://github.com/launchdarkly/python-ai-sdk/issues/346)) ([e6aa573](https://github.com/launchdarkly/python-ai-sdk/commit/e6aa573f2da86c3967c3e4369f7152cbad16edd3))


### Bug Fixes

* **ai:** raise the ai-server floor, document opencode timeout and failure tracking ([#353](https://github.com/launchdarkly/python-ai-sdk/issues/353)) ([e1ca18e](https://github.com/launchdarkly/python-ai-sdk/commit/e1ca18efe061b7f1ed199d383ff1833c5c994769))

## [1.1.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-1.0.0...launchdarkly-ai-python-1.1.0) (2026-11-12)


### Experimental

* **shadow-requests:** add experimental shadow_config wrapper ([#250](https://github.com/launchdarkly/python-ai-sdk/issues/250)) ([8b81491](https://github.com/launchdarkly/python-ai-sdk/commit/8b81491b46dfbbfce132f98cdb49320281ff2d3c))

## [1.0.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-0.4.0...launchdarkly-ai-python-1.0.0) (2026-10-30)


### ⚠ BREAKING CHANGES

* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218))
* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234))
* **evaluations:** promote Evaluations from Code to core ([#235](https://github.com/launchdarkly/python-ai-sdk/issues/235))

### Features

* **evaluations:** promote Evaluations from Code to core ([#235](https://github.com/launchdarkly/python-ai-sdk/issues/235)) ([0bc43a5](https://github.com/launchdarkly/python-ai-sdk/commit/0bc43a5e4ff890e2450a040f9e4481087a49a42c))


### Bug Fixes

* **AIC-3568:** give the barrel core's __all__, and drop private-spec references ([#234](https://github.com/launchdarkly/python-ai-sdk/issues/234)) ([88e57e6](https://github.com/launchdarkly/python-ai-sdk/commit/88e57e627d0b01b6fe89961e75d9efe08a3d9fdb))
* **AIC-3598:** make Python packaging and public types GA-ready ([#218](https://github.com/launchdarkly/python-ai-sdk/issues/218)) ([5860b40](https://github.com/launchdarkly/python-ai-sdk/commit/5860b40078f69febc522680ec76519c25274a606))


### Documentation

* state that Agent Skills and Evaluations from Code need 1.0.0 ([#191](https://github.com/launchdarkly/python-ai-sdk/issues/191)) ([fe3ef08](https://github.com/launchdarkly/python-ai-sdk/commit/fe3ef0886b231bd7aa06e3c274174ec84a5f29f4))

## [0.4.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-0.3.0...launchdarkly-ai-python-0.4.0) (2026-10-27)


### ⚠ BREAKING CHANGES

* **skills:** promote Agent Skills to core ([#210](https://github.com/launchdarkly/python-ai-sdk/issues/210))

### Features

* **skills:** promote Agent Skills to core ([#210](https://github.com/launchdarkly/python-ai-sdk/issues/210)) ([715815f](https://github.com/launchdarkly/python-ai-sdk/commit/715815fb37b1fd3f5a537bbd5b3a6237b90fc9fb))

## [0.3.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-0.2.0...launchdarkly-ai-python-0.3.0) (2026-10-23)


### ⚠ BREAKING CHANGES

* **evaluations:** mark evaluations from code as experimental ([#157](https://github.com/launchdarkly/python-ai-sdk/issues/157))

### Experimental

* **evaluations:** mark evaluations from code as experimental ([#157](https://github.com/launchdarkly/python-ai-sdk/issues/157)) ([1389765](https://github.com/launchdarkly/python-ai-sdk/commit/138976570f6893ffae82aa909a79803d142d566c))

## [0.2.0](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-0.1.8...launchdarkly-ai-python-0.2.0) (2026-10-09)


### ⚠ BREAKING CHANGES

* **evaluations:** take tools as a list of EvalTool, with inline definitions ([#105](https://github.com/launchdarkly/python-ai-sdk/issues/105))
* **evaluations:** rename Tool to EvalTool, freeze it, and make tools.get async
* **evaluations:** take tools as a list of Tool

### Experimental

* **evaluations:** rename Tool to EvalTool, freeze it, and make tools.get async ([4b8a819](https://github.com/launchdarkly/python-ai-sdk/commit/4b8a81936b9345048be7c05cd9842e07a32a421d))
* **evaluations:** take tools as a list of EvalTool, with inline definitions ([#105](https://github.com/launchdarkly/python-ai-sdk/issues/105)) ([cad1547](https://github.com/launchdarkly/python-ai-sdk/commit/cad1547154270695c0e9a8673a4daa12a8161a35))
* **evaluations:** take tools as a list of Tool ([0a92b13](https://github.com/launchdarkly/python-ai-sdk/commit/0a92b13a75869361c28a6efb5cf6b94bfdb5907c))
* **skills:** add experimental Agent Skills under `launchdarkly_ai_server.experimental.skills` ([dfb519c](https://github.com/launchdarkly/python-ai-sdk/commit/dfb519ce3ef4514af992c4bd4dddd8adc8f6aeef))


### Features

* **client:** warn about unrecognized `init_client` options instead of ignoring them silently ([dfb519c](https://github.com/launchdarkly/python-ai-sdk/commit/dfb519ce3ef4514af992c4bd4dddd8adc8f6aeef))


### Bug Fixes

* **client:** `init_client` adopts a client only after telemetry setup succeeds, and closes a client it built when setup fails ([dfb519c](https://github.com/launchdarkly/python-ai-sdk/commit/dfb519ce3ef4514af992c4bd4dddd8adc8f6aeef))
* **client:** `shutdown()` releases the global OpenTelemetry tracer provider the SDK registered, so a later `init_client` exports spans again ([dfb519c](https://github.com/launchdarkly/python-ai-sdk/commit/dfb519ce3ef4514af992c4bd4dddd8adc8f6aeef))

## [0.1.8](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-0.1.7...launchdarkly-ai-python-0.1.8) (2026-09-30)


### Features

* **evaluations:** preserve the tool trajectory for judges ([#89](https://github.com/launchdarkly/python-ai-sdk/issues/89)) ([bcaa8c8](https://github.com/launchdarkly/python-ai-sdk/commit/bcaa8c80ae3859e332ddf391e867d9beed42a0f6))

## [0.1.7](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-0.1.6...launchdarkly-ai-python-0.1.7) (2026-09-21)


### Features

* **evaluations:** add LD judge event support ([#63](https://github.com/launchdarkly/python-ai-sdk/issues/63)) ([ce61644](https://github.com/launchdarkly/python-ai-sdk/commit/ce616444ba39ba3c1fc4954410357ccf744d4bf9))


### Documentation

* **evaluations:** document criteria, judge handlers, and scoring policy ([5f5a626](https://github.com/launchdarkly/python-ai-sdk/commit/5f5a626a2406774010485a070546ab27cc5d86fb))
* **evaluations:** use a customer-style judge key in examples ([ceca049](https://github.com/launchdarkly/python-ai-sdk/commit/ceca049617b1cac362789aafbe7465759aed0762))
* remove the internal staging host from a public repo ([00b8dba](https://github.com/launchdarkly/python-ai-sdk/commit/00b8dba7d7fe2d5997a7f61f23eb240f77823042))
* remove the internal staging host from a public repo ([#96](https://github.com/launchdarkly/python-ai-sdk/issues/96)) ([1ad638d](https://github.com/launchdarkly/python-ai-sdk/commit/1ad638d208d7185a83900cfd3de1ae6c817eb451))
* replace stale launchdarkly-ai package name with launchdarkly-ai-python ([#40](https://github.com/launchdarkly/python-ai-sdk/issues/40)) ([3256db7](https://github.com/launchdarkly/python-ai-sdk/commit/3256db77a8f3e54c08635ea3a8157e60e5aa0f8b))

## [0.1.6](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-0.1.5...launchdarkly-ai-python-0.1.6) (2026-09-08)


### Bug Fixes

* document docs link in package docstrings ([#76](https://github.com/launchdarkly/python-ai-sdk/issues/76)) ([b75366d](https://github.com/launchdarkly/python-ai-sdk/commit/b75366df3a740753d45995f93d649d46e1ddf6b7))

## [0.1.5](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-0.1.4...launchdarkly-ai-python-0.1.5) (2026-09-08)


### Bug Fixes

* pin hatchling build backend to a metadata-compatible range ([#73](https://github.com/launchdarkly/python-ai-sdk/issues/73)) ([1f293a6](https://github.com/launchdarkly/python-ai-sdk/commit/1f293a60a772de1f7c7b3f05caba0c0b22c5591e))

## [0.1.4](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-0.1.3...launchdarkly-ai-python-0.1.4) (2026-09-08)


### Features

* emit $ld:ai:sdk:info event per AI package ([#62](https://github.com/launchdarkly/python-ai-sdk/issues/62)) ([65136a3](https://github.com/launchdarkly/python-ai-sdk/commit/65136a3aa07d1245b28c38a7f38946a3c75a4516))
* **evaluations:** configure run link UI base ([4cbcbd6](https://github.com/launchdarkly/python-ai-sdk/commit/4cbcbd66e2dd4eed0be931924ee7246d430474df))
* **evaluations:** emit generation events ([311b012](https://github.com/launchdarkly/python-ai-sdk/commit/311b012937a8d4862165ee35b038597df6c7badb))
* **evaluations:** event-based offline evaluations runner ([#39](https://github.com/launchdarkly/python-ai-sdk/issues/39)) ([4239739](https://github.com/launchdarkly/python-ai-sdk/commit/4239739fc8fd62bfac7113c9d7778e4146a8bb28))
* run client-side evaluations from the SDK ([50fee37](https://github.com/launchdarkly/python-ai-sdk/commit/50fee37c88b2bc207544bd7a28bf3d4d00a34875))


### Bug Fixes

* **evaluations:** accept a BYOC client without an SDK key and reject NaN poll values ([ab5a4e5](https://github.com/launchdarkly/python-ai-sdk/commit/ab5a4e5d9cb6d29b189f3efde6cea1f0336ba0b4))

## [0.1.3](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-0.1.2...launchdarkly-ai-python-0.1.3) (2026-08-07)


### Bug Fixes

* update module docstrings across all packages ([1c53ea3](https://github.com/launchdarkly/python-ai-sdk/commit/1c53ea3c248c5d3b4f5a553ae71d9a6fa9144bcc))
* update module docstrings across all packages ([#24](https://github.com/launchdarkly/python-ai-sdk/issues/24)) ([3b5f82b](https://github.com/launchdarkly/python-ai-sdk/commit/3b5f82b7b65eee735fee5a49d28c8bd6a7feb3dc))

## [0.1.2](https://github.com/launchdarkly/python-ai-sdk/compare/launchdarkly-ai-python-0.1.1...launchdarkly-ai-python-0.1.2) (2026-08-07)


### Features

* initial commit — LaunchDarkly AI SDK for Python ([0c74677](https://github.com/launchdarkly/python-ai-sdk/commit/0c7467797a86b3346631c1289941df0f6ac6595b))
* initial commit — LaunchDarkly AI SDK for Python ([#1](https://github.com/launchdarkly/python-ai-sdk/issues/1)) ([1cfbf42](https://github.com/launchdarkly/python-ai-sdk/commit/1cfbf4259aa3e75f4c30a0594636b889626eb6a6))


### Bug Fixes

* add module docstring to ai package ([c916e7a](https://github.com/launchdarkly/python-ai-sdk/commit/c916e7aa8db24e4cf0d04347eb1ce288d602f9f2))
* add module docstring to ai package ([#19](https://github.com/launchdarkly/python-ai-sdk/issues/19)) ([47fd243](https://github.com/launchdarkly/python-ai-sdk/commit/47fd24361596f7828f06179b2be275b28619469e))

## 0.1.0 (2026-07-31)


### Features

* initial commit — LaunchDarkly AI SDK for Python ([0c74677](https://github.com/launchdarkly/python-ai-sdk/commit/0c7467797a86b3346631c1289941df0f6ac6595b))
* initial commit — LaunchDarkly AI SDK for Python ([#1](https://github.com/launchdarkly/python-ai-sdk/issues/1)) ([1cfbf42](https://github.com/launchdarkly/python-ai-sdk/commit/1cfbf4259aa3e75f4c30a0594636b889626eb6a6))

## Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
