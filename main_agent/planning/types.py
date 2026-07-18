from dataclasses import dataclass


@dataclass
class Intent:
    from_planet_id:   int
    target_planet_id: int
    num_ships:        int
    priority:         str          # "expand" | "attack" | "reinforce"
    min_capture:      int = 0      # planner's arrival-time threshold;
                                   # exec drops if send < this
    eta:              int = 0      # absolute game turn when this fleet arrives
