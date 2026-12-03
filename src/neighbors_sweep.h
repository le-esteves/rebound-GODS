#ifndef REB_NEIGHBORS_SWEEP_H
#define REB_NEIGHBORS_SWEEP_H
struct reb_simulation;
void reb_sweep_neighbors_update(struct reb_simulation* r);
void reb_sweep_neighbors_resolve(struct reb_simulation* r);
void reb_sweep_neighbors_invalidate(struct reb_simulation* r);
void reb_sweep_neighbors_free(struct reb_simulation* r);
#endif
