#include "nut_thread_example.h"
#include "../generated/pieces.h"
#include "bullet4/collision/narrow_phase/convex_utility.h"
#include "imgui.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

using b4::Quat;
using b4::Vec3;

namespace
{
Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(float s, Vec3 a) { return {s * a.x, s * a.y, s * a.z}; }
float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
Vec3 rotate(Quat q, Vec3 v)
{
	const Vec3 u(q.x, q.y, q.z), t = 2.f * cross(u, v);
	return v + q.w * t + cross(u, t);
}
Vec3 unrotate(Quat q, Vec3 v) { return rotate(Quat(-q.x, -q.y, -q.z, q.w), v); }
Vec3 position(const Placed& a) { return {a.p[0], a.p[1], a.p[2]}; }
Quat turn(const Placed& a) { return {a.q[0], a.q[1], a.q[2], a.q[3]}; }
Placed between(const Placed& a, const Placed& b, float t)
{
	Placed c;
	for (int k = 0; k < 3; ++k)
		c.p[k] = a.p[k] + t * (b.p[k] - a.p[k]);
	float same = 0, size = 0;
	for (int k = 0; k < 4; ++k)
		same += a.q[k] * b.q[k];
	for (int k = 0; k < 4; ++k)
	{
		c.q[k] = (1 - t) * a.q[k] + (same < 0 ? -t : t) * b.q[k];
		size += c.q[k] * c.q[k];
	}
	for (float& x : c.q)
		x /= std::sqrt(size);
	return c;
}

//	Convex pieces as one mesh to draw, and their faces to find what the mouse points at.
struct Solid
{
	struct Plane
	{
		Vec3 n;
		float d;  // inside: dot(n, x) + d <= 0
	};
	std::vector<std::vector<Plane>> pieces;
	std::vector<float> vertices;
	std::vector<int> indices;

	//	round: faces that meet at a blunt angle share their normals.
	void add(const float* points, int count, bool round)
	{
		b4_AlignedObjectArray<b4_Vector3> p;
		for (int k = 0; k < count; ++k)
			p.push_back(b4_MakeVector3(points[3 * k], points[3 * k + 1], points[3 * k + 2]));
		b4_ConvexUtility hull;
		if (!hull.initializePolyhedralFeatures(&p[0], p.size(), true))
			throw std::runtime_error("a piece of the scene has no hull");
		pieces.emplace_back();
		auto normal = [&](int f) { return Vec3(hull.m_faces[f].m_plane[0], hull.m_faces[f].m_plane[1], hull.m_faces[f].m_plane[2]); };
		for (int f = 0; f < hull.m_faces.size(); ++f)
		{
			const b4_AlignedObjectArray<int>& corners = hull.m_faces[f].m_indices;
			const Vec3 flat = normal(f);
			pieces.back().push_back({flat, hull.m_faces[f].m_plane[3]});
			const int first = int(vertices.size() / 9);
			for (int j = 0; j < corners.size(); ++j)
			{
				Vec3 n = flat;
				for (int g = 0; round && g < hull.m_faces.size(); ++g)
					if (g != f && dot(normal(g), flat) > 0.7f && hull.m_faces[g].m_indices.findLinearSearch(corners[j]) < hull.m_faces[g].m_indices.size())
						n = n + normal(g);
				n = (1 / std::sqrt(dot(n, n))) * n;
				const b4_Vector3& v = hull.m_vertices[corners[j]];
				vertices.insert(vertices.end(), {v.x, v.y, v.z, 1, n.x, n.y, n.z, 0, 0});
			}
			for (int j = 1; j + 1 < corners.size(); ++j)
				indices.insert(indices.end(), {first, first + j, first + j + 1});
		}
	}
	void add(const float* points, const int* start, int from, int to, bool round = false)
	{
		for (int k = from; k < to; ++k)
			add(points + 3 * start[k], start[k + 1] - start[k], round);
	}
	//	How far along the ray (in the solid's frame) its first face is; < 0: it misses.
	float hit(Vec3 from, Vec3 along) const
	{
		float best = -1;
		for (const std::vector<Plane>& piece : pieces)
		{
			float in = 0, out = 1e9f;
			for (const Plane& f : piece)
			{
				const float rate = dot(f.n, along), height = dot(f.n, from) + f.d;
				if (std::fabs(rate) < 1e-9f)
					out = height > 0 ? -1.f : out;
				else if (rate < 0)
					in = std::max(in, -height / rate);
				else
					out = std::min(out, -height / rate);
			}
			if (in <= out && in > 0 && (best < 0 || in < best))
				best = in;
		}
		return best;
	}
};

constexpr float kLift = 0.888f;  // the table's feet stand on the floor; the robot's frame is at its base
constexpr float kPause = 0.8f;   // [s] to look at how an episode ended, if there is one robot
constexpr int kMostRobots = 64;
const Vec3 kGold(0.95f, 0.62f, 0.12f), kGreen(0.15f, 0.85f, 0.3f), kRed(0.9f, 0.15f, 0.1f);

class NutThreadExample final : public b4::Example
{
public:
	NutThreadExample(const PlayOptions& options, int episodes) : m_options(options), m_episodes(episodes) {}

	void defineParams(b4::ParamList& p) override
	{
		p.addInt("Robots", std::min(std::max(m_options.robots, 1), kMostRobots), 1, kMostRobots, true, "Each at an episode of its own");
		p.addCombo("Nut at first", {"anywhere", "away from the bolt", "on the bolt", "above the bolt"}, m_options.start + 1, true,
				   "The start states the episodes are drawn from: the task's three families, or all of them");
		p.addBool("Training's noise", m_options.noise, false, "Random actions around the policy's means, as in training");
		p.addFloat("Pull at most", 100, 1, 300, false, "[N] What a right-drag pulls the nut or the arm with");
		p.addBool("Follow the nut", true, false, "The camera goes with it, if there is one robot");
		p.addButton("New episode", "Of all robots; the present ones do not count (N)");
		p.addButton("Evaluate", "One episode each of many more robots, unseen: the policy's success rate");
	}

	void setup(b4::ExampleContext& ctx) override
	{
		m_scene = ctx.scene;
		try
		{
			build(ctx);
		}
		catch (const std::exception& e)
		{
			m_player.reset();
			ctx.statusText = e.what();
			std::fprintf(stderr, "%s\n", e.what());
		}
	}
	void teardown(b4::ExampleContext&) override
	{
		m_player.reset();
		m_evaluation.reset();
	}

	void step(b4::ExampleContext& ctx, float dt) override
	{
		if (!m_player)
			return;
		b4::ParamList& p = *ctx.params;
		if (p.getBool("Training's noise") != m_options.noise)
			m_player->setNoise(m_options.noise = p.getBool("Training's noise"));
		if (ctx.solver->gravity != m_options.gravity)
			m_player->setGravity(m_options.gravity = ctx.solver->gravity);
		if (p.consumeButton("New episode"))
			restart();
		if (p.consumeButton("Evaluate") && !m_evaluation)
			beginEvaluation();

		if (m_pause > 0)
			m_pause -= dt;
		else
			for (m_time += dt; m_time >= kPlayerTick && m_pause <= 0; m_time -= kPlayerTick)
				tick();
		draw(ctx, m_pause > 0 ? 1 : m_time / kPlayerTick);
		if (m_evaluation)
			evaluate();

		char text[160];
		const int k = m_player->robots() > 1 ? 0 : std::snprintf(text, sizeof(text), "%.1f s of 16 s  |  ", m_player->seconds(0));
		std::snprintf(text + k, sizeof(text) - k, "%d of %d threaded", m_won, m_ended);
		ctx.statusText = text;
		ctx.bodyCount = m_player->robots() * kThings;
	}

	bool onPick(b4::ExampleContext& ctx, Vec3 from, Vec3 along, float& distance) override
	{
		if (!m_player)
			return false;
		along = (1 / std::sqrt(dot(along, along))) * along;
		int robot = -1, thing = 0;
		float nearest = 1e9f;
		for (int w = 0; w < m_player->robots(); ++w)
		{
			const Placed* at = &m_now[size_t(w) * kThings];
			for (const Part& part : m_parts)
			{
				if (part.thing < 0)
					continue;
				const Placed& a = at[part.thing];
				const float t = part.solid.hit(unrotate(turn(a), from - origin(w) - position(a)), unrotate(turn(a), along));
				if (t > 0 && t < nearest)
					nearest = t, robot = w, thing = part.thing;
			}
			//	(the nut is small: near it is good enough, unless something stands before it)
			const Vec3 nut = nutCentre(w) - from;
			const float t = dot(nut, along), aside = std::sqrt(std::max(dot(nut, nut) - t * t, 0.f));
			if (t > 0 && aside < 0.013f + 0.008f * t && t < nearest + 0.03f)
				nearest = t, robot = w, thing = kNutThing;
		}
		if (robot < 0 || !thing)  // (nothing, or a robot's base)
			return false;
		m_held = robot;
		const Vec3 point = from + nearest * along - origin(robot);
		const float at[3] = {point.x, point.y, point.z};
		distance = nearest;
		return m_player->grab(robot, thing, at, ctx.params->getFloat("Pull at most", 100));
	}
	void onDrag(b4::ExampleContext&, Vec3 from, Vec3 along, float distance) override
	{
		if (!m_player)
			return;
		along = (1 / std::sqrt(dot(along, along))) * along;
		m_mouse = from + distance * along;
		const Vec3 to = m_mouse - origin(m_held);
		const float at[3] = {to.x, to.y, to.z};
		m_player->moveTo(at);
		m_dragged = true;
	}
	void onRelease(b4::ExampleContext&) override
	{
		if (m_player)
			m_player->letGo();
		m_dragged = false;
	}
	void onKey(b4::ExampleContext&, int key, bool down) override
	{
		if (down && (key == 'n' || key == 'N'))
			restart();
	}

	void drawGui(b4::ExampleContext&) override
	{
		if (!m_player)
			return;
		ImGui::Spacing();
		ImGui::TextDisabled("Right-drag the nut, the arm or the board");
		if (m_evaluation)
		{
			ImGui::SeparatorText("Evaluation");
			ImGui::ProgressBar(m_evaluation->done(), ImVec2(-1, 0));
		}
		else if (m_score.episodes)
		{
			ImGui::SeparatorText("Evaluation");
			ImGui::Text("%d of %d threaded%s", m_score.succeeded, m_score.episodes, percent(m_score.succeeded, m_score.episodes).c_str());
			for (int k = 0; k < kStarts; ++k)
				if (m_score.episodesOf[k])
					ImGui::TextWrapped("%s:%s", kStartNames[k], percent(m_score.succeededOf[k], m_score.episodesOf[k]).c_str());
			ImGui::TextDisabled("%s, %.1f s", m_scoreOf.c_str(), m_scoreSeconds);
		}
		ImGui::SeparatorText("Episodes here");
		ImGui::Text("%d on its own, %d threaded%s", m_ended, m_won, percent(m_won, m_ended).c_str());
		if (m_helped)
			ImGui::Text("%d touched, %d threaded%s", m_helped, m_helpedWon, percent(m_helpedWon, m_helped).c_str());
		for (size_t k = m_last.size(); k-- > 0;)
		{
			const Player::Ended& e = m_last[k];
			const Vec3 c = e.succeeded ? kGreen : kRed;
			ImGui::TextColored(ImVec4(c.x, c.y, c.z, 1), "%s", e.how);
			ImGui::SameLine();
			ImGui::Text("after %.1f s%s", e.seconds, e.helped ? ", touched" : "");
		}
		ImGui::Spacing();
		ImGui::TextDisabled("%s", m_options.policy.c_str());
	}
	const char* helpText() const override
	{
		return "Right-drag: pull the nut or the arm, slide the board on the table. N: new episode. Episodes you had a hand in are "
			   "counted apart.\nThe physics is this task's own: of the solver's settings only the gravity counts, for the nut (the "
			   "arm's weight is compensated, as in the original).";
	}

private:
	//	Something to draw: a robot's body or thing it belongs to; -1: the table.
	struct Part
	{
		int thing;
		Solid solid;
		Vec3 color;
		b4::MaterialType material;
		float roughness;
		int shape = -1;
	};

	PlayOptions m_options;
	int m_episodes;
	b4::ExampleScene* m_scene = nullptr;
	std::unique_ptr<Player> m_player;
	std::vector<Part> m_parts;
	std::vector<int> m_instances;       // robots x parts
	std::vector<Placed> m_before, m_now;  // robots x things, at the last two ticks
	std::vector<float> m_glow;            // [s] robots: how long the nut still shows how the last episode ended
	std::vector<uint8_t> m_glowWon;
	int m_columns = 1, m_held = 0;
	float m_time = 0, m_pause = 0;
	bool m_dragged = false, m_first = true;
	Vec3 m_mouse, m_camera;
	int m_ended = 0, m_won = 0, m_helped = 0, m_helpedWon = 0;  // (helped ones apart)
	std::vector<Player::Ended> m_last;
	std::unique_ptr<Evaluation> m_evaluation;
	std::chrono::steady_clock::time_point m_evaluationBegan;
	Score m_score;
	std::string m_scoreOf;
	float m_scoreSeconds = 0;

	static std::string percent(int some, int all)
	{
		char text[32] = "";
		if (all)
			std::snprintf(text, sizeof(text), " (%.1f %%)", 100. * some / all);
		return text;
	}
	Vec3 origin(int robot) const
	{
		const int rows = (m_player->robots() + m_columns - 1) / m_columns;
		return {1.7f * (robot / m_columns - 0.5f * (rows - 1)), 1.9f * (robot % m_columns - 0.5f * (m_columns - 1)), kLift};
	}
	Vec3 nutCentre(int robot) const
	{
		const Placed& nut = m_now[size_t(robot) * kThings + kNutThing];
		return origin(robot) + position(nut) + rotate(turn(nut), Vec3(0, 0, 0.01916f));
	}

	void build(b4::ExampleContext& ctx)
	{
		using namespace pieces;
		using b4::MaterialType;
		PlayOptions o = m_options;
		o.robots = std::min(std::max(ctx.params->getInt("Robots", 1), 1), kMostRobots);
		o.start = ctx.params->getInt("Nut at first", 0) - 1;
		o.noise = ctx.params->getBool("Training's noise");
		if (m_first && o.gravity != PlayOptions().gravity)  // (else, and from then on, the panel's)
			ctx.solver->gravity = o.gravity;
		m_first = false;
		o.gravity = ctx.solver->gravity;
		m_options = o;
		m_player = std::make_unique<Player>(o);
		m_columns = int(std::ceil(std::sqrt(float(o.robots))));
		m_time = m_pause = 0;
		m_ended = m_won = m_helped = m_helpedWon = 0;
		m_last.clear();

		//	The shapes the physics was made from: convex pieces, none of UW Lab's meshes. (The table's last piece is a roof
		//	over the robot: it would only be in the way of the light.)
		m_parts.clear();
		auto part = [&](int thing, Vec3 color, MaterialType material, float roughness) -> Solid&
		{
			m_parts.push_back({thing, {}, color, material, roughness});
			return m_parts.back().solid;
		};
		const Vec3 white(0.78f, 0.80f, 0.83f), dark(0.10f, 0.105f, 0.115f), pad(0.20f, 0.21f, 0.23f);
		for (int k = 0; k < kRobotPieces; ++k)
		{
			const bool arm = k >= 9, tip = kRobotPieceBody[k] == 9 || kRobotPieceBody[k] == 11;
			part(kRobotPieceBody[k], arm ? white : tip ? pad : dark, MaterialType::Lambertian, 0.3f).add(kRobotPoints, kRobotStart, k, k + 1, true);
		}
		part(kNutThing, kGold, MaterialType::Metal, 0.18f).add(kNutPoints, kNutStart, 0, kNutPieces);
		part(kBoltThing, {0.72f, 0.75f, 0.80f}, MaterialType::Metal, 0.2f).add(kBoltPoints, kBoltStart, 0, kBoltPieces);
		part(kBoardThing, {0.30f, 0.38f, 0.48f}, MaterialType::Lambertian, 0.3f).add(kBoardPoints, kBoardStart, 0, kBoardPieces);
		part(-1, {0.42f, 0.43f, 0.45f}, MaterialType::Lambertian, 0.4f).add(kTablePoints, kTableStart, 0, 2);
		part(-1, {0.25f, 0.26f, 0.28f}, MaterialType::Lambertian, 0.4f).add(kTablePoints, kTableStart, 2, kTablePieces - 1);

		m_scene->addMarbleFloor(20, 4, 0.5f, 2);
		for (Part& p : m_parts)
		{
			p.shape = m_scene->registerMesh(p.solid.vertices.data(), int(p.solid.vertices.size() / 9), p.solid.indices.data(), int(p.solid.indices.size()));
			m_scene->setShapeMaterial(p.shape, p.material, p.roughness);
			if (p.thing >= 0 && p.thing < kNutThing)
				m_scene->setShapeCoat(p.shape, 0.05f, 0.1f);
		}
		const size_t all = size_t(o.robots) * kThings;
		m_before.assign(all, {}), m_now.assign(all, {});
		m_glow.assign(o.robots, 0), m_glowWon.assign(o.robots, 0);
		m_instances.clear();
		for (int w = 0; w < o.robots; ++w)
		{
			m_player->place(w, &m_now[size_t(w) * kThings]);
			for (const Part& p : m_parts)
			{
				const Placed a = p.thing < 0 ? Placed{{0, 0, 0}, {0, 0, 0, 1}} : m_now[size_t(w) * kThings + p.thing];
				m_instances.push_back(m_scene->addInstance(p.shape, origin(w) + position(a), turn(a), p.color));
			}
		}
		m_before = m_now;
		m_scene->commitTransforms();

		const bool alone = o.robots == 1;
		m_camera = nutCentre(0);
		m_scene->setCamera(alone ? m_camera : Vec3(0.3f, 0, kLift), alone ? 0.5f : 1.4f + 1.3f * m_columns, 60, alone ? -22.f : -30.f, 2, 0.01f, 100);
		m_scene->setLightPosition(m_camera + Vec3(6, 5, 10));
		m_scene->setShadowMapWorldSize(alone ? 2.5f : 2.5f + 2 * m_columns);
		ctx.defaultFlyCamera = false;  // (around the nut)
	}

	void tick()
	{
		m_before = m_now;
		m_player->tick();
		const int n = m_player->robots();
		for (int w = 0; w < n; ++w)
		{
			m_player->place(w, &m_now[size_t(w) * kThings]);
			if (m_player->begun(w))  // (elsewhere all at once)
				std::copy_n(&m_now[size_t(w) * kThings], int(kThings), &m_before[size_t(w) * kThings]);
			m_glow[w] = std::max(m_glow[w] - kPlayerTick, 0.f);
		}
		for (const Player::Ended& e : m_player->ended())
		{
			++(e.helped ? m_helped : m_ended);
			(e.helped ? m_helpedWon : m_won) += e.succeeded;
			m_last.push_back(e);
			if (m_last.size() > 4)
				m_last.erase(m_last.begin());
			m_glow[e.robot] = n == 1 ? kPlayerTick : 1.f;
			m_glowWon[e.robot] = e.succeeded;
			if (n == 1)
				m_pause = kPause;
		}
	}

	void draw(b4::ExampleContext& ctx, float t)
	{
		const size_t parts = m_parts.size();
		for (int w = 0; w < m_player->robots(); ++w)
			for (size_t k = 0; k < parts; ++k)
			{
				const int thing = m_parts[k].thing;
				if (thing < 0)
					continue;
				const size_t at = size_t(w) * kThings + thing;
				const Placed a = between(m_before[at], m_now[at], t);
				m_scene->setTransform(m_instances[size_t(w) * parts + k], origin(w) + position(a), turn(a));
				if (thing == kNutThing)
					m_scene->setColor(m_instances[size_t(w) * parts + k], m_glow[w] <= 0 ? kGold : m_glowWon[w] ? kGreen : kRed);
			}
		m_scene->commitTransforms();
		const Vec3 nut = nutCentre(0);
		if (ctx.params->getBool("Follow the nut") && m_player->robots() == 1)
		{
			const Vec3 step = 0.12f * (nut - m_camera);
			m_scene->shiftCameraTarget(step);
			m_camera = m_camera + step;
		}
		float at[3];
		if (m_dragged && m_player->holding(at))
			m_scene->drawLine(origin(m_held) + Vec3(at[0], at[1], at[2]), m_mouse, Vec3(0.2f, 0.95f, 0.45f), 3);
	}

	void restart()
	{
		if (!m_player)
			return;
		for (int w = 0; w < m_player->robots(); ++w)
			m_player->restart(w);
		m_pause = 0;
	}

	void beginEvaluation()
	{
		PlayOptions o = m_options;
		o.robots = m_episodes;
		try
		{
			m_evaluation = std::make_unique<Evaluation>(o);
			m_evaluationBegan = std::chrono::steady_clock::now();
			m_scoreOf = std::string(o.noise ? "with noise" : "mean actions");
		}
		catch (const std::exception& e)
		{
			std::fprintf(stderr, "%s\n", e.what());
		}
	}
	void evaluate()
	{
		if (m_evaluation->step())
			return;
		m_score = m_evaluation->score();
		m_scoreSeconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - m_evaluationBegan).count();
		m_evaluation.reset();
		std::printf("%d of %d episodes threaded (%s)\n", m_score.succeeded, m_score.episodes, m_scoreOf.c_str());
		std::fflush(stdout);
	}
};
}  // namespace

b4::ExampleFactory nutThreadExample(const PlayOptions& options, int episodes)
{
	return [=] { return std::make_unique<NutThreadExample>(options, episodes); };
}
