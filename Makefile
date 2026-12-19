CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wextra
PYTHON ?= python3
DEVICE ?= cpu

rules19.so: rules19.cpp mcts19.cpp board19.hpp
	$(CXX) $(CXXFLAGS) -fPIC -shared rules19.cpp mcts19.cpp -o $@.tmp
	mv $@.tmp $@

.PHONY: test serve evaluate clean
test: rules19.so
	$(PYTHON) -B -m unittest checks19 test_app

serve: rules19.so
	$(PYTHON) -B server.py

evaluate: rules19.so
	$(PYTHON) -B learn19.py eval --device $(DEVICE)

clean:
	rm -f rules19.so rules19.so.tmp
	rm -rf __pycache__ training/__pycache__
