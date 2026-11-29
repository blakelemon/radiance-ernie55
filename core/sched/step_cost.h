/* step_cost.h -- a decode step's wall time as a function of its query rows, measured online.
 *
 * A decode step's cost moves with the rows it carries (each sequence's verified token and its
 * drafts): the routed experts and every other weight read per row. Both speculation policies
 * weigh a draft's expected yield against that cost (lookup.h, draft.h), and both need the cost of
 * row counts they have not run yet. So step times are kept by row count: a timed count is its
 * mean; one between two timed counts lies on the line between them; one outside them is the
 * nearest timed count scaled by a prior shape, 1 + row_cost (R - 1); with nothing timed it is
 * that shape itself, unitless. Only ratios of costs are used.
 *
 * Row counts move by themselves as sequences come and go, so a policy holding one window still
 * times its neighbours' row counts without ever trying them.
 */
#pragma once
#include <cmath>
#include <cstdint>

namespace rad {

class StepCost {
public:
    /* A running mean for the first samples, then a moving average with a half-life of 32 steps:
     * long enough to average out one-off costs (a tier copy, a recording, a prefix-cache trim),
     * short enough to follow a context growing by a few thousand tokens over a reply. */
    static constexpr double kHalfLife = 32.0;
    /* Once a key has 4 samples one step counts for at most 4x its mean: a step that waited on a
     * recording or a host stall says nothing about its row count. Below 4 samples the mean is not
     * a trustworthy reference to clip against. */
    static constexpr double kOutlier = 4.0;
    static constexpr int64_t kClipAfter = 4;
    /* Row counts are kept exactly up to 128, then in bands of 32. */
    enum { kExact = 128, kBand = 32, kKeys = 160 };

    /* `row_cost` is the prior shape's slope: the share of a one-row step each further row adds. */
    explicit StepCost(double row_cost = 0.0) : row_cost_(row_cost) {}

    /* Forgets every sample and takes a slope. */
    void reset(double row_cost) {
        row_cost_ = row_cost;
        for (int k = 0; k < kKeys; ++k) { r_[k] = 0.0; ms_[k] = 0.0; n_[k] = 0; }
    }

    /* A step of `rows` query rows took `ms`. Nonsense is not a sample. */
    void sample(int64_t rows, double ms) {
        if (rows < 1 || !(ms > 0.0) || !std::isfinite(ms)) return;
        const int k = key(rows);
        double&  m = ms_[k];
        double&  r = r_[k];
        int64_t& n = n_[k];
        if (n >= kClipAfter && ms > kOutlier * m) ms = kOutlier * m;
        const double w = std::fmax(1.0 - std::exp2(-1.0 / kHalfLife), 1.0 / (double)(n + 1));
        m = n ? m + w * (ms - m) : ms;
        r = n ? r + w * ((double)rows - r) : (double)rows;
        ++n;
    }

    /* A. Experiment (RADIANCE_DRAFT_COST_FIT, draft.h): price a row count outside the timed ones
     * on a least-squares line through all of them instead of the prior's ratio. Off by default;
     * DraftController::configure sets it from the environment, a test sets it here. */
    void set_fit(bool on) { fit_ = on; }
    bool fit() const { return fit_; }

    /* The expected wall time of a step of `rows` rows: ms once anything is timed, else the
     * unitless prior. */
    double cost(int64_t rows) const {
        if (rows < 1) rows = 1;
        const double R = (double)rows;
        /* The timed keys either side, by the mean rows of their samples (monotone in the key). */
        int lo = -1, hi = -1;
        for (int k = 0; k < kKeys; ++k) {
            if (n_[k] <= 0) continue;
            if (r_[k] <= R) lo = k;
            if (r_[k] >= R && hi < 0) hi = k;
        }
        if (lo >= 0 && hi >= 0) {
            const double r0 = r_[lo], r1 = r_[hi];
            if (lo == hi || r1 <= r0) return ms_[lo];
            return ms_[lo] + (ms_[hi] - ms_[lo]) * (R - r0) / (r1 - r0);
        }
        if (lo >= 0) return edge_cost(R, lo);
        if (hi >= 0) return edge_cost(R, hi);
        return prior(R);
    }

    /* Samples behind a row count's key: for tests and logs. */
    int64_t samples(int64_t rows) const { return n_[key(rows)]; }

private:
    /* One-sided: `R` is beyond every timed key and `e` is the nearest one. The prior's ratio,
     * unless set_fit() and two timed keys let the line through them all carry it (edge_slope). */
    double edge_cost(double R, int e) const {
        if (!fit_) return ms_[e] * prior(R) / prior(r_[e]);
        double slope = 0.0;
        if (!edge_slope(e, &slope)) return ms_[e] * prior(R) / prior(r_[e]);
        const double c = ms_[e] + slope * (R - r_[e]);
        return c > 0.0 ? c : 1e-9;   /* a step costs something, even extrapolated down */
    }

    /* The least-squares slope, ms a row, through every timed key (r_[k], ms_[k]) weighted by
     * min(n_[k], 16), clamped to [0, the prior's slope at `e`]: never steeper than the shape the
     * prior would have priced, never falling. False with under two timed keys, or with no spread
     * in their row counts (a vertical line has no slope). */
    bool edge_slope(int e, double* slope) const {
        double sw = 0.0, sr = 0.0, sm = 0.0, srr = 0.0, srm = 0.0;
        int timed = 0;
        for (int k = 0; k < kKeys; ++k) {
            if (n_[k] <= 0) continue;
            const double w = (double)(n_[k] < 16 ? n_[k] : 16);
            sw  += w;
            sr  += w * r_[k];
            sm  += w * ms_[k];
            srr += w * r_[k] * r_[k];
            srm += w * r_[k] * ms_[k];
            ++timed;
        }
        if (timed < 2) return false;
        const double var = sw * srr - sr * sr;
        if (!(var > 0.0)) return false;
        double s = (sw * srm - sr * sm) / var;
        const double prior_slope = ms_[e] * row_cost_ / prior(r_[e]);
        if (s > prior_slope) s = prior_slope;   /* never steeper than the prior's shape */
        if (!(s > 0.0)) s = 0.0;                /* and never falling */
        *slope = s;
        return true;
    }

    double  row_cost_ = 0.0;
    bool    fit_ = false;
    double  r_[kKeys] = {};     /* mean rows of the samples in each key */
    double  ms_[kKeys] = {};
    int64_t n_[kKeys] = {};

    static int key(int64_t rows) {
        if (rows < 1) rows = 1;
        if (rows <= kExact) return (int)(rows - 1);
        const int64_t k = kExact + (rows - kExact - 1) / kBand;
        return (int)(k < kKeys ? k : kKeys - 1);
    }
    double prior(double rows) const { return 1.0 + row_cost_ * (rows - 1.0); }
};

}  /* namespace rad */
