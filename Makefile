CXX ?= clang++
FLAGS = -std=c++20 -O3 -march=native -Wall -Wextra

.PHONY: gradcheck train analyze assets

gradcheck: build/gradcheck   # seconds
	./build/gradcheck

train: build/train           # about 2.5 minutes on 8 cores
	./build/train data 5000

analyze: build/analyze       # about 4.5 minutes on 8 cores
	./build/analyze data build

assets:                      # needs the maps that analyze writes to build/
	node scripts/assets.mjs

build/%: engine/%.cpp engine/model.hpp
	@mkdir -p build
	$(CXX) $(FLAGS) $(if $(filter gradcheck,$*),,-ffast-math) -pthread $< -o $@
