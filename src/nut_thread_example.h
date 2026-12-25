// The trained policy as an example in Bullet 4's example browser: watch it, get in its way, score it.
#pragma once
#include "b4_example.h"
#include "player.h"

constexpr const char* kNutThreadExample = "Nut threading, UR7e";
//	For b4::ExampleBrowser::addExample or b4::ExampleRegistry: options as the window starts, episodes: those of its
//	"Evaluate" button.
b4::ExampleFactory nutThreadExample(const PlayOptions& options, int episodes);
