/* Native inner kernel for rl.geometry.first_hit_turn (the rollout hot path).
 *
 * BIT-IDENTICAL to the Python implementation: it calls the same libm functions
 * (cos/sin/sqrt/hypot/atan2) that CPython's `math` module wraps, mirroring the
 * float expressions and their evaluation order operation-for-operation. This is
 * what lets it pass the exact-equality port-equivalence gate that numpy/numba
 * (separate SIMD math, last-ULP drift) would fail.
 *
 * Planet position per phase mirrors geometry.predicted_position, comet-first:
 *   - comet planets read precomputed engine paths (predict_comet_position),
 *     which run out after `comet_len` phases -> position "invalid" (Python None);
 *   - orbiting planets are pure trig of (orb_r, base_theta, av*phase);
 *   - static planets stay at (px, py).
 *
 * Build (done lazily by _geomkernel.py): cc -O3 -shared -fPIC.
 */
#include <math.h>

/* Mirrors geometry.swept_circle_hit exactly. */
static int swept_circle_hit(double fsx, double fsy, double fex, double fey,
                            double tsx, double tsy, double tex, double tey,
                            double target_radius) {
    double rel_x  = fsx - tsx;
    double rel_y  = fsy - tsy;
    double rel_dx = (fex - fsx) - (tex - tsx);
    double rel_dy = (fey - fsy) - (tey - tsy);
    double a = rel_dx * rel_dx + rel_dy * rel_dy;
    double b = 2.0 * (rel_x * rel_dx + rel_y * rel_dy);
    double c = rel_x * rel_x + rel_y * rel_y - target_radius * target_radius;
    if (a < 1e-12)
        return c <= 0.0;
    double disc = b * b - 4.0 * a * c;
    if (disc < 0.0)
        return 0;
    double root = sqrt(disc);
    double t_enter = (-b - root) / (2.0 * a);
    double t_exit  = (-b + root) / (2.0 * a);
    return (t_exit >= 0.0 && t_enter <= 1.0);
}

/* Mirrors geometry.crosses_sun exactly. */
static int crosses_sun(double fx, double fy, double tx, double ty,
                       double sun_x, double sun_y, double sun_radius) {
    double dx = tx - fx, dy = ty - fy;
    double l2 = dx * dx + dy * dy;
    if (l2 == 0.0)
        return hypot(fx - sun_x, fy - sun_y) < sun_radius;
    double t = ((sun_x - fx) * dx + (sun_y - fy) * dy) / l2;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    return hypot(fx + t * dx - sun_x, fy + t * dy - sun_y) < sun_radius;
}

/* Per-planet arrays (length n_planets) shared by every call this turn. */
struct planets {
    const double *px, *py, *pradius;     /* current position + collision radius */
    const int *is_orbiting;
    const double *orb_r, *base_theta;    /* orbital invariants (hypot/atan2) */
    const int *is_comet;
    const int *comet_len;                /* valid future phases per comet planet */
    const double *comet_x, *comet_y;     /* flattened [n_planets * max_phase] */
    int max_phase;                       /* stride of comet_x / comet_y */
    double av, sun_x, sun_y;
};

/* Position of planet j at integer phase; returns 1 if defined, 0 for the
 * comet "ran out of path" case (geometry.predict_comet_position -> None). */
static int planet_pos(const struct planets *P, int j, int phase,
                      double *ox, double *oy) {
    if (P->is_comet[j]) {
        if (phase >= P->comet_len[j])
            return 0;
        int k = j * P->max_phase + phase;
        *ox = P->comet_x[k];
        *oy = P->comet_y[k];
        return 1;
    }
    if (P->is_orbiting[j]) {
        double theta = P->base_theta[j] + P->av * (double)phase;
        *ox = P->sun_x + P->orb_r[j] * cos(theta);
        *oy = P->sun_y + P->orb_r[j] * sin(theta);
        return 1;
    }
    *ox = P->px[j];
    *oy = P->py[j];
    return 1;
}

/*
 * Returns the first turn (1..max_turns) the fleet's swept segment hits the
 * target, or -1 for "no hit" (sun-cross, obstacle blocked, comet target with no
 * position, or never hits) -- exactly geometry.first_hit_turn's None.
 */
int first_hit_turn_c(double from_x, double from_y, double source_radius,
                     int target_idx, int n_planets,
                     const double *px, const double *py, const double *pradius,
                     const int *is_orbiting, const double *orb_r,
                     const double *base_theta,
                     const int *is_comet, const int *comet_len,
                     const double *comet_x, const double *comet_y, int max_phase,
                     double angular_velocity, double speed, double angle,
                     int max_turns, int phase_offset,
                     double sun_x, double sun_y, double sun_radius,
                     double launch_clearance) {
    struct planets P = {px, py, pradius, is_orbiting, orb_r, base_theta,
                        is_comet, comet_len, comet_x, comet_y, max_phase,
                        angular_velocity, sun_x, sun_y};
    double dx = cos(angle);
    double dy = sin(angle);
    double fx = from_x + dx * (source_radius + launch_clearance);
    double fy = from_y + dy * (source_radius + launch_clearance);
    double tgt_radius = pradius[target_idx];

    for (int turn = 1; turn <= max_turns; ++turn) {
        int ph_start = turn - 1 + phase_offset;
        int ph_end   = turn + phase_offset;
        if (ph_start < 0) ph_start = 0;
        if (ph_end < 0) ph_end = 0;
        double old_fx = fx, old_fy = fy;
        fx += dx * speed;
        fy += dy * speed;

        double tsx, tsy, tex, tey;
        /* target: if either endpoint is undefined (comet path ended) -> None */
        if (!planet_pos(&P, target_idx, ph_start, &tsx, &tsy) ||
            !planet_pos(&P, target_idx, ph_end, &tex, &tey))
            return -1;
        if (swept_circle_hit(old_fx, old_fy, fx, fy, tsx, tsy, tex, tey, tgt_radius))
            return turn;
        if (crosses_sun(old_fx, old_fy, fx, fy, sun_x, sun_y, sun_radius))
            return -1;

        for (int j = 0; j < n_planets; ++j) {
            if (j == target_idx)
                continue;
            double osx, osy, oex, oey;
            /* obstacle: skip when either endpoint is undefined */
            if (!planet_pos(&P, j, ph_start, &osx, &osy) ||
                !planet_pos(&P, j, ph_end, &oex, &oey))
                continue;
            if (swept_circle_hit(old_fx, old_fy, fx, fy, osx, osy, oex, oey, pradius[j]))
                return -1;
        }
    }
    return -1;
}
