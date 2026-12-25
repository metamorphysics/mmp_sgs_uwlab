// Plays a trained policy in this port's physics (nothing of the original is needed):
//   build/play [policy.ckpt] [options]                    in a window, Bullet 4's example browser: watch it, get in its way
//   build/play [policy.ckpt] --episodes 2048 [options]    no window: its success rate
#include "player.h"
#ifdef NUT_THREAD_WINDOW
#include "b4_browser.h"
#include "nut_thread_example.h"
#endif
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace
{
const char* const kUsage =
	"usage: play [policy] [options]\n"
	"  policy             a checkpoint of build/train, or a policy.net (policies/nut_thread/005650.ckpt)\n"
	"  --episodes N       no window: the success rate over N episodes\n"
	"  --noise            the training's random actions, not their means\n"
	"  --seed N           (2)\n"
	"  --start K          the nut at first: 0 in the hand, away from the bolt; 1 on the bolt or just above it; 2 in the hand,\n"
	"                     above the bolt (all of them)\n"
	"  --gravity G        the nut's [m/s^2] (9.81)\n"
	"  --bank FILE        the start states (data/reset_bank.bin)\n"
#ifdef NUT_THREAD_WINDOW
	"in the window:\n"
	"  --robots N         (1)\n"
	"  --viewer pathtracer\n"
	"  --width W --height H --font-scale F --no-ui\n"
	"  --steps N --screenshot FILE.png    end after so many pictures, and keep the last\n"
	"  --record FILE.b4rec, --replay FILE.b4rec    what was done with the mouse and the panel\n"
#endif
	;

int evaluate(const PlayOptions& o)
{
	const auto began = std::chrono::steady_clock::now();
	Evaluation e(o);
	while (e.step())
		;
	const Score s = e.score();
	const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
	auto percent = [&](int k, int n) { return 100. * k / (n > 0 ? n : 1); };
	std::printf("%d episodes, %s, seed %u: success %.1f%%, out of time %.1f%%, arm too fast %.1f%%, nut lost %.1f%%, blown up %.1f%%\n", s.episodes,
				o.noise ? "the training's noise" : "mean actions", o.seed, percent(s.succeeded, s.episodes), percent(s.timedOut, s.episodes),
				percent(s.fast, s.episodes), percent(s.lost, s.episodes), percent(s.blown, s.episodes));
	for (int k = 0; k < kStarts; ++k)
		if (s.episodesOf[k])
			std::printf("  nut %-32s %5.1f%% of %d\n", kStartNames[k], percent(s.succeededOf[k], s.episodesOf[k]), s.episodesOf[k]);
	std::printf("  %.1f s an episode; %.1f s for all\n", s.meanSeconds, seconds);
	return 0;
}
}  // namespace

int main(int argc, char** argv)
{
	PlayOptions o;
	int episodes = 0;
#ifdef NUT_THREAD_WINDOW
	b4::BrowserOptions window;
	window.title = "Nut threading, in Bullet 4's example browser";
	window.offline = true;
#endif
	try
	{
		for (int i = 1; i < argc; ++i)
		{
			const std::string name = argv[i];
			auto value = [&]() -> std::string
			{
				if (i + 1 >= argc)
					throw std::runtime_error(name + " needs a value");
				return argv[++i];
			};
			auto number = [&]
			{
				const std::string v = value();
				char* end = nullptr;
				const double x = std::strtod(v.c_str(), &end);
				if (v.empty() || *end)
					throw std::runtime_error(name + ": '" + v + "' is no number");
				return x;
			};
			if (name == "--help" || name == "-h")
				return std::printf("%s", kUsage), 0;
			else if (name.compare(0, 2, "--"))
				o.policy = name;
			else if (name == "--episodes")
			{
				if ((episodes = int(number())) < 1)
					throw std::runtime_error("--episodes: at least one");
			}
			else if (name == "--noise")
				o.noise = true;
			else if (name == "--seed")
				o.seed = unsigned(number());
			else if (name == "--start")
				o.start = int(number());
			else if (name == "--gravity")
				o.gravity = float(number());
			else if (name == "--bank")
				o.bank = value();
#ifdef NUT_THREAD_WINDOW
			else if (name == "--robots")
				o.robots = int(number());
			else if (name == "--viewer")
			{
				const std::string v = value();
				window.pathTracer = v == "pathtracer";
				window.autoPathTracer = v == "auto";
			}
			else if (name == "--width")
				window.width = int(number());
			else if (name == "--height")
				window.height = int(number());
			else if (name == "--font-scale")
				window.fontScale = float(number());
			else if (name == "--no-ui")
				window.showUI = false;
			else if (name == "--steps")
				window.steps = int(number());
			else if (name == "--screenshot")
				window.screenshot = value();
			else if (name == "--record")
				window.recordFile = value();
			else if (name == "--replay")
				window.replayFile = value();
			else if (name == "--headless")
				window.headless = true;
#endif
			else
				throw std::runtime_error("no option " + name + "\n" + kUsage);
		}
		for (const std::string& file : {o.policy, o.bank})
			if (!std::ifstream(file))
				throw std::runtime_error("no file " + file + " (run it in the repository's folder)");
		if (episodes)
		{
			o.robots = episodes;
			return evaluate(o);
		}
#ifdef NUT_THREAD_WINDOW
		b4::ExampleBrowser browser;
		browser.addExample("Robotics", kNutThreadExample, "A trained policy picks up an M16 nut and threads it onto its bolt",
						   nutThreadExample(o, 2048));
		return browser.run(window);
#else
		throw std::runtime_error("built without the window (-DNUT_THREAD_WINDOW=OFF): only --episodes N");
#endif
	}
	catch (const std::exception& e)
	{
		std::fprintf(stderr, "play: %s\n", e.what());
		return 1;
	}
}
