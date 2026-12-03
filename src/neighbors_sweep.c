/* Spatial sweep-and-prune neighbor list for LEAPFROG_ADA soft-sphere contacts.
 * Particle storage is never sorted here. Each thread owns its candidate buffer;
 * the merged list is sorted/unique so each physical pair contributes once.
 * This path supports open/unbounded and orthogonal periodic domains, not shear
 * or distributed MPI ghost particles. The legacy hard-sphere path is separate.
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include "rebound.h"
#include "neighbors_sweep.h"
#include "tree.h"
#ifdef OPENMP
#include <omp.h>
#endif

struct neighbor_interval { double lo, hi; int particle; };
struct neighbor_pair { int i, j; };
struct neighbor_buffer { struct neighbor_pair* pairs; size_t n, capacity; };
struct reb_sweep_neighbors {
    int valid, boundary;
    unsigned int n, check;
    double skin, last_t;
    struct reb_vec3d box;
    struct reb_vec3d* reference;
    struct neighbor_interval* intervals;
    size_t reference_capacity, interval_capacity;
    struct neighbor_buffer* buffers;
    int threads;
};

static void* neighbor_resize(void* p, size_t bytes){
    void* q=realloc(p,bytes ? bytes : 1);
    if (!q) reb_exit("Out of memory allocating sweep neighbors.");
    return q;
}

void reb_sweep_neighbors_invalidate(struct reb_simulation* r){
    if (r->ri_lfada.neighbors) r->ri_lfada.neighbors->valid=0;
}

void reb_sweep_neighbors_free(struct reb_simulation* r){
    struct reb_sweep_neighbors* s=r->ri_lfada.neighbors;
    if (!s) return;
    free(s->reference); free(s->intervals);
    for (int t=0;t<s->threads;t++) free(s->buffers[t].pairs);
    free(s->buffers); free(s);
    r->ri_lfada.neighbors=NULL;
}

static struct reb_vec6d neighbor_image(const struct reb_simulation* r, int i, int j){
    struct reb_vec6d g={0};
    if (r->boundary==REB_BOUNDARY_PERIODIC){
        const struct reb_particle a=r->particles[i], b=r->particles[j];
        g.x=-r->boxsize.x*nearbyint((a.x-b.x)/r->boxsize.x);
        g.y=-r->boxsize.y*nearbyint((a.y-b.y)/r->boxsize.y);
        g.z=-r->boxsize.z*nearbyint((a.z-b.z)/r->boxsize.z);
    }
    return g;
}

static double neighbor_distance2(const struct reb_simulation* r, int i, int j, struct reb_vec6d g){
    const struct reb_particle a=r->particles[i], b=r->particles[j];
    const double x=a.x+g.x-b.x, y=a.y+g.y-b.y, z=a.z+g.z-b.z;
    return x*x+y*y+z*z;
}

static int interval_compare(const void* a, const void* b){
    const struct neighbor_interval *x=a, *y=b;
    if (x->lo!=y->lo) return x->lo<y->lo ? -1 : 1;
    return (x->particle>y->particle)-(x->particle<y->particle);
}

static int collision_compare(const void* a, const void* b){
    const struct reb_collision *x=a, *y=b;
    if (x->p1!=y->p1) return (x->p1>y->p1)-(x->p1<y->p1);
    return (x->p2>y->p2)-(x->p2<y->p2);
}

static void neighbor_append(struct neighbor_buffer* b, int i, int j){
    if (b->n==b->capacity){
        b->capacity=b->capacity ? 2*b->capacity : 256;
        b->pairs=neighbor_resize(b->pairs,b->capacity*sizeof(*b->pairs));
    }
    b->pairs[b->n++]=(struct neighbor_pair){i<j ? i:j, i<j ? j:i};
}

static void neighbor_build(struct reb_simulation* r, struct reb_sweep_neighbors* s){
    const double skin=r->ri_lfada.neighbor_skin;
    size_t count=0;
    if (s->interval_capacity < 2*(size_t)r->N){
        s->interval_capacity=2*(size_t)r->N;
        s->intervals=neighbor_resize(s->intervals,s->interval_capacity*sizeof(*s->intervals));
    }
    for (unsigned int i=0;i<r->N;i++){
        const struct reb_particle p=r->particles[i];
        const double reach=p.r+.5*skin;
        if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z) || !isfinite(reach) || p.r<0.){
            reb_exit("Invalid position/radius in soft-sphere neighbor search.");
        }
        if (r->boundary==REB_BOUNDARY_PERIODIC){
            const double length=r->boxsize.x;
            const double x=p.x-length*floor(p.x/length); // [0,L)
            if (2.*reach>=length){
                s->intervals[count++]=(struct neighbor_interval){0.,length,(int)i};
            }else if (x-reach<0.){
                s->intervals[count++]=(struct neighbor_interval){0.,x+reach,(int)i};
                s->intervals[count++]=(struct neighbor_interval){x-reach+length,length,(int)i};
            }else if (x+reach>=length){
                s->intervals[count++]=(struct neighbor_interval){x-reach,length,(int)i};
                s->intervals[count++]=(struct neighbor_interval){0.,x+reach-length,(int)i};
            }else{
                s->intervals[count++]=(struct neighbor_interval){x-reach,x+reach,(int)i};
            }
        }else{
            s->intervals[count++]=(struct neighbor_interval){p.x-reach,p.x+reach,(int)i};
        }
    }
    if (count) qsort(s->intervals,count,sizeof(*s->intervals),interval_compare);
    int threads=1;
#ifdef OPENMP
    threads=omp_get_max_threads();
#endif
    if (threads>s->threads){
        s->buffers=neighbor_resize(s->buffers,threads*sizeof(*s->buffers));
        memset(s->buffers+s->threads,0,(threads-s->threads)*sizeof(*s->buffers));
        s->threads=threads;
    }
    for (int t=0;t<s->threads;t++) s->buffers[t].n=0;
#pragma omp parallel
    {
        int thread=0;
#ifdef OPENMP
        thread=omp_get_thread_num();
#endif
        struct neighbor_buffer* buffer=&s->buffers[thread];
#pragma omp for schedule(dynamic,64)
        for (size_t a=0;a<count;a++){
            const struct neighbor_interval first=s->intervals[a];
            for (size_t b=a+1;b<count && s->intervals[b].lo<=first.hi;b++){
                const int i=first.particle, j=s->intervals[b].particle;
                if (i==j) continue;
                const double cutoff=r->particles[i].r+r->particles[j].r+skin;
                if (neighbor_distance2(r,i,j,neighbor_image(r,i,j)) <= cutoff*cutoff){
                    neighbor_append(buffer,i,j);
                }
            }
        }
    }
    size_t total=0;
    for (int t=0;t<s->threads;t++) total+=s->buffers[t].n;
    if (total>INT_MAX) reb_exit("Too many sweep neighbor pairs.");
    if ((size_t)r->N_allocated_collisions<total){
        r->collisions=neighbor_resize(r->collisions,total*sizeof(*r->collisions));
        r->N_allocated_collisions=(int)total;
    }
    size_t k=0;
    for (int t=0;t<s->threads;t++) for (size_t p=0;p<s->buffers[t].n;p++){
        struct reb_collision c={0};
        c.p1=s->buffers[t].pairs[p].i; c.p2=s->buffers[t].pairs[p].j;
        r->collisions[k++]=c;
    }
    if (total) qsort(r->collisions,total,sizeof(*r->collisions),collision_compare);
    r->collisions_N=0;
    for (size_t p=0;p<total;p++){
        if (p && !collision_compare(&r->collisions[p],&r->collisions[r->collisions_N-1])) continue;
        r->collisions[r->collisions_N++]=r->collisions[p];
    }
    if (r->ri_lfada.neighbor_check_displacement){
        if (s->reference_capacity<r->N){
            s->reference_capacity=r->N;
            s->reference=neighbor_resize(s->reference,s->reference_capacity*sizeof(*s->reference));
        }
        for (unsigned int i=0;i<r->N;i++){
            s->reference[i]=(struct reb_vec3d){r->particles[i].x,r->particles[i].y,r->particles[i].z};
        }
    }
    s->n=r->N; s->skin=skin; s->check=r->ri_lfada.neighbor_check_displacement;
    s->boundary=r->boundary; s->box=r->boxsize; s->last_t=r->t; s->valid=1;
    r->ri_lfada.neighbor_rebuilds++;
}

void reb_sweep_neighbors_update(struct reb_simulation* r){
    if (!isfinite(r->ri_lfada.neighbor_skin) || r->ri_lfada.neighbor_skin<0.
            || r->ri_lfada.neighbor_check_displacement>1){
        reb_exit("neighbor_skin must be >=0 and neighbor_check_displacement must be 0 or 1.");
    }
    if (r->boundary==REB_BOUNDARY_SHEAR) reb_exit("Soft-sphere neighbor sweep does not support shear boundaries.");
#ifdef MPI
    if (r->mpi_num>1) reb_exit("Soft-sphere neighbor sweep does not support distributed MPI particles.");
#endif
    if (r->boundary==REB_BOUNDARY_PERIODIC &&
            (!(r->boxsize.x>0.) || !(r->boxsize.y>0.) || !(r->boxsize.z>0.))){
        reb_exit("Periodic neighbor sweep requires positive box dimensions.");
    }
    if (!r->ri_lfada.neighbors){
        r->ri_lfada.neighbors=calloc(1,sizeof(struct reb_sweep_neighbors));
        if (!r->ri_lfada.neighbors) reb_exit("Cannot allocate sweep neighbor cache.");
    }
    struct reb_sweep_neighbors* s=r->ri_lfada.neighbors;
    int rebuild=!s->valid || s->n!=r->N || s->skin!=r->ri_lfada.neighbor_skin
        || s->check!=r->ri_lfada.neighbor_check_displacement || s->boundary!=(int)r->boundary
        || memcmp(&s->box,&r->boxsize,sizeof(s->box)) || s->skin==0.
        || (r->ri_lfada.step_counter==0 && s->last_t!=r->t);
    if (!rebuild && r->ri_lfada.neighbor_check_displacement){
        const double threshold2=.25*s->skin*s->skin;
        int moved=0;
#pragma omp parallel for reduction(|:moved) if(r->N>1024)
        for (unsigned int i=0;i<r->N;i++){
            double x=r->particles[i].x-s->reference[i].x;
            double y=r->particles[i].y-s->reference[i].y;
            double z=r->particles[i].z-s->reference[i].z;
            if (r->boundary==REB_BOUNDARY_PERIODIC){
                x-=r->boxsize.x*nearbyint(x/r->boxsize.x);
                y-=r->boxsize.y*nearbyint(y/r->boxsize.y);
                z-=r->boxsize.z*nearbyint(z/r->boxsize.z);
            }
            moved |= x*x+y*y+z*z >= threshold2;
        }
        if (moved){ rebuild=1; r->ri_lfada.neighbor_displacement_rebuilds++; }
    }
    if (rebuild) neighbor_build(r,s);
}

void reb_sweep_neighbors_resolve(struct reb_simulation* r){
    if (!r->collision_resolve) reb_exit("Soft-sphere neighbor sweep requires a contact callback.");
    for (;;){
        reb_sweep_neighbors_update(r);
        for (unsigned int i=0;i<r->N;i++) r->ri_lfada.par_soft_acc[i]=(struct reb_vec3d){0};
        int removed=0;
        for (int k=0;k<r->collisions_N;k++){
            struct reb_collision c=r->collisions[k];
            c.gb=neighbor_image(r,c.p1,c.p2);
            const double contact=r->particles[c.p1].r+r->particles[c.p2].r;
            if (neighbor_distance2(r,c.p1,c.p2,c.gb)>contact*contact) continue;
            const int outcome=r->collision_resolve(r,c);
            if (outcome){
                /* Remove higher index first, then rebuild because callbacks may
                 * merge mass/radius and the tree may permute particle indices.
                 * Restart accumulation so remapped pairs are not counted twice. */
                const unsigned int old_n=r->N;
                if (outcome&2) reb_simulation_remove_particle(r,c.p2,0);
                if (outcome&1) reb_simulation_remove_particle(r,c.p1,0);
                if (r->tree_root) reb_simulation_update_tree(r);
                reb_sweep_neighbors_invalidate(r);
                if (r->N>=old_n) reb_exit("Contact callback requested removal without removing particles.");
                removed=1;
                break;
            }
        }
        if (!removed) break;
    }
}
