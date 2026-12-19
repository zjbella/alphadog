CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wextra
PYTHON ?= python3
DEVICE ?= cpu
MODEL ?= models/best.pt

rules19.so: rules19.cpp mcts19.cpp board19.hpp
	$(CXX) $(CXXFLAGS) -fPIC -shared rules19.cpp mcts19.cpp -o $@.tmp
	mv $@.tmp $@

.PHONY: test serve evaluate clean offline record
test: rules19.so
	$(PYTHON) -B -m unittest checks19 training.test_preference test_app

offline: rules19.so
	$(PYTHON) -B export19.py --model "$(MODEL)"

record: rules19.so
	$(PYTHON) -B record19.py --video --model "$(MODEL)"

serve: rules19.so
	$(PYTHON) -B server.py --model "$(MODEL)"

evaluate: rules19.so
	$(PYTHON) -B learn19.py eval --against "$(MODEL)" --device $(DEVICE)

clean:
	rm -f rules19.so rules19.so.tmp
	rm -rf __pycache__ training/__pycache__
