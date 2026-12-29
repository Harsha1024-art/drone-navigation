#!/bin/sh
# Record the live parts of the final video from a running application (about 5 minutes, real time).
# sh scripts/record_final_video.sh PLAYWRIGHT_CORE_DIR http://127.0.0.1:8765
cd "$(dirname "$0")/.." || exit 1
rec() { node scripts/record_app.mjs "$LIB" "$URL" "logs/recordings/$1" "$2" "$3"; }
LIB="$1"; URL="$2"
rec busy '{"method":"A*","environment":"kollwitz-busy","seed":"2","condition":"normal","battery":"full"}' '{"tail":5}'
rec noshield '{"method":"A*","environment":"kollwitz-busy","seed":"2","condition":"no_shield","battery":"full"}' '{"tail":5}'
rec crash '{"method":"A*","environment":"kollwitz-busy","seed":"14","condition":"normal","battery":"full"}' '{"tail":6}'
rec battery '{"method":"A*","environment":"kollwitz","seed":"45","condition":"normal","battery":"low"}' '{"tail":6}'
rec ppo '{"method":"PPO","environment":"kollwitz","seed":"17","condition":"normal","battery":"full"}' '{"tail":4}'
rec hybrid '{"method":"PPO-guided RRT*","environment":"arena","seed":"501","condition":"normal","battery":"full"}' '{"tail":4}'
