// A trained policy at the task, in this port's physics: a scored evaluation, and robots that play on while somebody
// watches and interferes. For build/play; no CUDA in this header.
#pragma once
#include <memory>
#include <string>
#include <vector>

constexpr float kPlayerTick = 0.01f;  // [s] what Player::tick advances: a controller tick; the policy acts every tenth
constexpr int kStarts = 3;            // families of start states
extern const char* const kStartNames[kStarts];

struct PlayOptions
{
	std::string policy = "policies/nut_thread/005650.ckpt";  // a checkpoint, or a policy.net
	std::string bank = "data/reset_bank.bin";
	int robots = 1;
	unsigned seed = 2;
	int start = -1;         // one of the families; -1: all
	bool noise = false;     // the training's random actions instead of their means
	float gravity = 9.81f;  // the nut's (the robot's is compensated)
};

//	One episode a robot over evenly drawn start states, by the original's success test.
struct Score
{
	int episodes = 0, succeeded = 0, timedOut = 0, fast = 0, lost = 0, blown = 0;  // fast: a joint past twice its speed limit
	int episodesOf[kStarts] = {}, succeededOf[kStarts] = {};
	double meanSeconds = 0;  // an episode's length
};
class Evaluation
{
public:
	explicit Evaluation(const PlayOptions& options);  // robots: how many episodes
	~Evaluation();
	bool step();         // a tenth of a second of all of them; false once the longest episode is over
	float done() const;  // the share of it that has been played
	Score score();

private:
	struct Table;
	std::unique_ptr<Table> t;
	int m_steps = 0;
};

//	What can be drawn and taken hold of: the robot's 13 bodies (generated/robot.h), then these. Poses are in the robot's
//	frame [m], quaternions x y z w.
enum Thing
{
	kNutThing = 13, kBoltThing, kBoardThing, kThings
};
struct Placed
{
	float p[3], q[4];
};

class Player
{
public:
	explicit Player(const PlayOptions& options);
	~Player();
	int robots() const;
	void tick();
	//	Where things are after the last tick. An episode that ended with it is still where it ended.
	void place(int robot, Placed* things) const;
	bool begun(int robot) const;     // the last tick was an episode's first
	float seconds(int robot) const;  // since the episode began

	struct Ended
	{
		int robot, start;
		bool succeeded, helped;  // helped: somebody had a hand in it
		const char* how;
		float seconds;
	};
	const std::vector<Ended>& ended() const { return m_ended; }  // with the last tick

	void restart(int robot);  // a new episode after the policy's present step; the old one is not reported
	void setNoise(bool on);
	void setGravity(float gravity);

	//	Hold of a point (in the robot's frame) of the nut or of a link: a spring to where moveTo says, of so many newtons
	//	at most. The board and its bolt slide over the table instead, as far as the arm reaches. False: the episode has
	//	just ended, and the next one begins elsewhere.
	bool grab(int robot, int thing, const float* at, float newtons);
	void moveTo(const float* to);
	void letGo();
	bool holding(float* at) const;  // where the point is now

private:
	struct Table;
	std::unique_ptr<Table> t;
	std::vector<Ended> m_ended;
	void pull();
};
