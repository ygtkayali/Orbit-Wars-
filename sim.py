def fleet_speed(num_ships: int) -> float:
    import math
    if num_ships <= 1:
        return 1.0
    speed = 1.0 + (5.0 - 1.0) * (math.log(num_ships) / math.log(1000)) ** 1.5
    return min(speed, 5.0)

import math

def travel_time(num_ships: int, dist: float) -> int:
    return math.ceil(dist / fleet_speed(num_ships))

print("Speed of 92:", fleet_speed(92))
for T in range(15, 20):
    expected_ships = 5 + 5 * T
    print(f"T={T}: expected defender = {expected_ships}")
