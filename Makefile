CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wextra
PYTHON ?= python3
DEVICE ?= cpu

rules19.so: rules19.cpp
	$(CXX) $(CXXFLAGS) -fPIC -shared $< -o $@.tmp
	mv $@.tmp $@

.PHONY: test serve evaluate clean
test: rules19.so
	$(PYTHON) -B -m unittest checks19 test_app

serve: rules19.so
	$(PYTHON) -B server.py

evaluate: rules19.so
	$(PYTHON) -B learn19.py eval --device $(DEVICE) --seed 73
	$(PYTHON) -B learn19.py eval --device $(DEVICE) --seed 2026
	$(PYTHON) -B assess_score.py
	$(PYTHON) -B diagnose19.py stage2/latest.pt

clean:
	rm -f rules19.so rules19.so.tmp
	rm -rf __pycache__ training/__pycache__
