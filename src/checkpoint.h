// The trainer's checkpoints (build/train writes them; tools/export_policy.py reads them too).
#pragma once
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

//	What a checkpoint holds: enough to go on training, and for tools/export_policy.py to read the actor.
struct Checkpoint
{
	std::vector<int> hidden, dims;       // dims: mmp_ppo_dims' (0: inputs, 9: a row of the actor's last layer)
	std::vector<long long> layout;       // offsets of the weights and biases, the actor's layers then the critic's
	std::vector<float> params, m, v, norm;
	float stepRate[2] = {};
	double normCount = 0;
	int iteration = 0;

	template <class T>
	static void put(std::ofstream& f, const std::vector<T>& x)
	{
		const int64_t n = int64_t(x.size());
		f.write(reinterpret_cast<const char*>(&n), 8);
		f.write(reinterpret_cast<const char*>(x.data()), std::streamsize(n * sizeof(T)));
	}
	template <class T>
	static void get(std::ifstream& f, std::vector<T>& x)
	{
		int64_t n = 0;
		f.read(reinterpret_cast<char*>(&n), 8);
		if (!f || n < 0 || n > (int64_t(1) << 30))
			throw std::runtime_error("a damaged checkpoint");
		x.resize(size_t(n));
		f.read(reinterpret_cast<char*>(x.data()), std::streamsize(n * sizeof(T)));
	}
	void write(const std::string& path) const
	{
		{
			std::ofstream f(path + ".part", std::ios::binary);
			f.write("NUTPPO01", 8);
			put(f, hidden), put(f, dims), put(f, layout), put(f, params), put(f, norm), put(f, m), put(f, v);
			f.write(reinterpret_cast<const char*>(&normCount), 8);
			f.write(reinterpret_cast<const char*>(stepRate), 8);
			f.write(reinterpret_cast<const char*>(&iteration), 4);
			if (!f)
				throw std::runtime_error("cannot write " + path);
		}
		std::filesystem::rename(path + ".part", path);
	}
	void read(const std::string& path)
	{
		std::ifstream f(path, std::ios::binary);
		char magic[8] = {};
		f.read(magic, 8);
		if (!f || std::memcmp(magic, "NUTPPO01", 8))
			throw std::runtime_error("no checkpoint at " + path);
		get(f, hidden), get(f, dims), get(f, layout), get(f, params), get(f, norm), get(f, m), get(f, v);
		f.read(reinterpret_cast<char*>(&normCount), 8);
		f.read(reinterpret_cast<char*>(stepRate), 8);
		f.read(reinterpret_cast<char*>(&iteration), 4);
		if (!f)
			throw std::runtime_error(path + " is cut short");
	}
};
