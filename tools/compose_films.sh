#!/bin/bash
# tools/compose_films.sh newton.mp4 traced.mp4 [outdir=docs]: the films of docs/, from one recorded episode drawn twice.
#   newton.mp4  reference/film_newton.py poses.npz newton.mp4 --episode k       (Newton's viewer: the collision shapes)
#   traced.mp4  tools/render_video.py poses.npz visuals.npz traced.mp4 --episode k --follow 0.4 \
#                   --hull left_inner_finger right_inner_finger                    (Metamorphysics' path tracer)
# Writes outdir/nut_thread.mp4 (Newton's, captioned), outdir/nut_thread_side_by_side.mp4 and outdir/nut_thread.jpg.
# Needs ffmpeg with drawtext; the font is FONT, else DejaVu Sans.
set -e
newton=$1; traced=$2; out=${3:-$(dirname "$0")/../docs}
[ -f "$newton" ] && [ -f "$traced" ] || { echo "usage: $0 newton.mp4 traced.mp4 [outdir]" >&2; exit 1; }
font=${FONT:-$(fc-match -f '%{file}' "DejaVu Sans")}
text=$(mktemp -d); trap 'rm -rf "$text"' EXIT
echo "UW-Nut-Thread-Ur7e-v0, original environment (Isaac Lab, Newton), real time" > "$text/title"
echo "Drawn by Newton's viewer: the shapes the physics collides with" > "$text/newton"
echo "Policy trained from nothing in 19 minutes on one GPU, C++/CUDA with Metamorphysics" > "$text/policy"
echo "Metamorphysics' path tracer: the scene's meshes, the fingertip pads as the hulls they collide with" > "$text/left"
echo "Newton's viewer: the shapes the physics collides with" > "$text/right"
echo "UW-Nut-Thread-Ur7e-v0, original environment (Isaac Lab, Newton), real time: one episode, drawn twice. Policy trained from nothing in 19 minutes on one GPU, C++/CUDA with Metamorphysics" > "$text/both"
say() {  # say file size colour x y: a line of text on a translucent box
	echo "drawtext=fontfile=$font:textfile=$text/$1:fontsize=$2:fontcolor=$3:x=$4:y=$5:box=1:boxcolor=black@0.45:boxborderw=8"
}
encode=(-c:v libx264 -crf 16 -preset slow -pix_fmt yuv420p -movflags +faststart)
ffmpeg -y -loglevel error -i "$newton" -vf "$(say title 28 white 40 h-124),$(say newton 22 0xdddddd 40 h-82),$(say policy 22 0xdddddd 40 h-48)" \
	"${encode[@]}" "$out/nut_thread.mp4"
plain() {  # plain file size colour x y: a line of text on the caption bar
	echo "drawtext=fontfile=$font:textfile=$text/$1:fontsize=$2:fontcolor=$3:x=$4:y=$5"
}
ffmpeg -y -loglevel error -i "$traced" -i "$newton" -filter_complex \
	"[0:v]scale=1280:720[a];[1:v]scale=1280:720[b];[a][b]hstack=2,pad=2560:800:0:0:black,$(plain left 24 white 24 732),$(plain right 24 white 1304 732),$(plain both 20 0xcccccc 24 768)" \
	"${encode[@]}" "$out/nut_thread_side_by_side.mp4"
ffmpeg -y -loglevel error -ss 3 -i "$out/nut_thread.mp4" -frames:v 1 -vf scale=1280:720 -q:v 3 "$out/nut_thread.jpg"
ls -la "$out/nut_thread.mp4" "$out/nut_thread_side_by_side.mp4" "$out/nut_thread.jpg"
