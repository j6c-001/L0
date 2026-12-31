FROM gcc:15 AS build

WORKDIR /opt/app
RUN git clone --depth 1 https://github.com/j6c-001/L0.git /opt/l0
COPY PrimeL0.cpp .
RUN g++ -O3 -march=native -std=c++23 -Wall -Wextra -Wpedantic \
    -I/opt/l0/include -pthread PrimeL0.cpp -o PrimeL0

FROM debian:bookworm-slim
WORKDIR /opt/app
COPY --from=build /opt/app/PrimeL0 /opt/app/PrimeL0
COPY --from=build /usr/local/lib64/libstdc++.so.6 /usr/lib/x86_64-linux-gnu/libstdc++.so.6
COPY --from=build /usr/local/lib64/libgcc_s.so.1 /usr/lib/x86_64-linux-gnu/libgcc_s.so.1
ENTRYPOINT ["./PrimeL0"]
