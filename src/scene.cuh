// The generated robot model (generated/robot.h), once for the host (scene) and once in constant memory (dscene).
#pragma once
#define SCENE scene
#define SCENE_CONST static const
#include "../generated/robot.h"
#undef SCENE
#undef SCENE_CONST
#ifdef __CUDACC__
#define SCENE dscene
#define SCENE_CONST __constant__ const
#include "../generated/robot.h"
#undef SCENE
#undef SCENE_CONST
#endif
