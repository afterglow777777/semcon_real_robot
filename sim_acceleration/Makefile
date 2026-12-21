.PHONY: test
libaxis.so: axis.c
	$(CC) -O3 -shared -fPIC -Wall -o $@ $< -lm

test: libaxis.so
	cd .. && python -m unittest sim_acceleration.check_timing -v
