import numpy as np
import matplotlib.pyplot as plt
import emcee
import warnings

G_SI = 6.67430e-11
DAY_S = 86400.0
rng = np.random.default_rng()

# def trapezoid_model(phase, H, depth, T_dur, T_flat, t0=0.0):
#     x = np.abs((phase - t0 + 0.5) % 1.0 - 0.5);

#     half_dur, half_flat = T_dur / 2.0, T_flat / 2.0
#     ingress = half_dur - half_flat

#     # T_flat == T_dur: top-hat transit
#     if ingress <= 0:
#         return np.where(x <= half_dur, H - depth, H)

#     return H - depth * np.clip((half_dur - x) / ingress, 0.0, 1.0)

def trapezoid_model(phase, H, depth, T_dur, T_flat,t0=0.0):
    ingress_duration = (T_dur - T_flat) / 2.0 # downward slope duration
    engress_duration = (T_dur - T_flat) / 2.0 # upward slope duration
    x = np.abs((phase - t0 + 0.5) % 1.0 - 0.5) # Calculate the absolute phase difference from the transit center
    
    half_duration = T_dur / 2.0 # Half of the total transit duration
    half_flat = T_flat / 2.0 # Half of the flat bottom duration
    ingress = half_duration - half_flat # Start of the ingress phase
    
    if ingress <= 0:
        return np.where(x <= half_duration, H - depth, H)
    return H - depth * np.clip((half_duration - x) / ingress, 0.0, 1.0)

def transit_model(t, t0, P, H, depth, T_dur, T_flat):
    if P <= 0:
        return np.full_like(np.asarray(t, dtype=float), np.nan)
    return trapezoid_model((np.asarray(t) - t0) / P, H, depth,
                           T_dur / P, T_flat / P, t0=0.0)

def log_likelihood_ta(params, t, flux, flux_err):
    t0, P, H, depth, T_dur, T_flat = params
    
    model_flux = transit_model(t,t0,P,H,depth,T_dur,T_flat)
    if not np.all(np.isfinite(model_flux)):
        return -np.inf
    residuals = flux - model_flux
    chi_squared = np.sum((residuals / flux_err) ** 2)
    return -0.5 * chi_squared
def log_prior_ta(params, t, P_guess=None, t_ref=None):
    if len(params) != 6 or not np.all(np.isfinite(params)):
        return -np.inf
    t0, P, H, depth, T_dur, T_flat = params
    t_ref = np.min(t) if t_ref is None else t_ref
    if not (P > 0 and t_ref <= t0 < t_ref + P):
        return -np.inf
    if P_guess is not None and not (0.5 * P_guess < P < 2.0 * P_guess):
        return -np.inf
    if not (0.5 < H < 1.5 and 0 < depth < H and 0 < T_dur < 0.5 * P
            and 0 <= T_flat <= T_dur):
        return -np.inf
    return 0.0

def log_posterior(params, t, flux, flux_err, P_guess=None, t_ref=None):
    lp = log_prior_ta(params, t, P_guess, t_ref)
    return lp + log_likelihood_ta(params, t, flux, flux_err) if np.isfinite(lp) else -np.inf

def run_mcmc(initial_params, t, flux, flux_err, n_walkers=32, n_steps=5000,
             P_guess=None, t_ref=None, seed=None):
    rng_local = np.random.default_rng(seed)
    initial = np.asarray(initial_params, dtype=float)
    ndim = len(initial)
    if ndim != 6 or n_walkers < 2 * ndim:
        raise ValueError("Use six parameters and at least 2*ndim walkers.")
    scales = np.array([1e-4, 1e-5, 1e-4, 1e-5, 1e-4, 1e-4])
    log_prob = lambda p: log_posterior(p, t, flux, flux_err, P_guess, t_ref)
    pos = np.empty((n_walkers, ndim))
    for i in range(n_walkers):
        for _ in range(10000):
            trial = initial + scales * rng_local.normal(size=ndim)
            if np.isfinite(log_prob(trial)):
                pos[i] = trial
                break
        else:
            raise ValueError("Could not initialize valid MCMC walkers.")
    sampler = emcee.EnsembleSampler(n_walkers, ndim, log_prob)
    sampler.run_mcmc(pos, n_steps, progress=True)
    return sampler
def plot_trace_ta(sampler,param_names=None):
    
    if param_names is None:
        param_names = ["t0","P","H","depth","T_dur","T_flat"]
    chain = sampler.get_chain()
    n_params = chain.shape[2]
    fig, axes = plt.subplots(n_params,1,figsize=(10, 12),sharex=True)

    if n_params == 1:
        axes = [axes]

    for i, (ax, name) in enumerate(
        zip(axes, param_names)
    ):
        ax.plot(
            chain[:, :, i],
            alpha=0.3,
            lw=0.5
        )

        ax.set_ylabel(name)
        ax.set_title(f"Trace: {name}")

    axes[-1].set_xlabel("Iteration")

    plt.tight_layout()
    plt.show()

def plot_posterior_ta(sampler,burn_in=1000,param_names=None):

    if param_names is None:
        param_names = ["t0","P","H","depth","T_dur","T_flat"]

    flat_chain = sampler.get_chain(discard=burn_in,flat=True)
    n_params = flat_chain.shape[1]
    fig, axes = plt.subplots(2,3,figsize=(14, 8))

    axes = axes.flatten()

    for i, name in enumerate(param_names):
        axes[i].hist(flat_chain[:, i],bins=30,density=True,alpha=0.7)

        median = np.median(flat_chain[:, i])
        lower = np.percentile(flat_chain[:, i],16)
        upper = np.percentile(flat_chain[:, i],84)

        axes[i].axvline(median, linestyle="--",lw=2,label=f"Median: {median:.6f}")
        axes[i].axvline(lower,linestyle="--",lw=1.5,alpha=0.7)

        axes[i].axvline(upper,linestyle="--",lw=1.5,alpha=0.7)

        axes[i].set_xlabel(name)
        axes[i].set_ylabel("Frequency")
        axes[i].set_title(f"Posterior: {name}")
        axes[i].legend()

    plt.tight_layout()
    plt.show()
def plot_trapezoid(t, flux_data, sampler, burn_in=1000):
    chain = sampler.get_chain(discard=burn_in, flat=True) if hasattr(sampler, "get_chain") else np.asarray(sampler)[burn_in:]
    t0, P, H, depth, T_dur, T_flat = np.median(chain, axis=0)
    model = transit_model(t, t0, P, H, depth, T_dur, T_flat)
    residuals = flux_data - model
    order = np.argsort(t)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    axes[0].scatter(np.asarray(t)[order], np.asarray(flux_data)[order], s=4, alpha=0.4, label="Data")
    axes[0].plot(np.asarray(t)[order], model[order], lw=2, label="Time-domain trapezoid")
    axes[0].set_ylabel("Flux")
    axes[0].set_title(f"Time-Domain Trapezoid Fit (P={P:.6f} d, T_dur={T_dur:.6f} d)")
    axes[0].legend()
    axes[1].scatter(np.asarray(t)[order], residuals[order], s=4, alpha=0.4)
    axes[1].axhline(0, lw=1)
    axes[1].set_xlabel("Time (days)")
    axes[1].set_ylabel("Residual")
    plt.tight_layout()
    plt.show()

def cut_transit_windows(t, flux, flux_err, P, t0, T_dur,
                        completeness_min=0.90, gap_cadences=3.0, mask_factor=1.0):
    order = np.argsort(t)
    t, flux, flux_err = (np.asarray(x)[order] for x in (t, flux, flux_err))
    cadence, t_ref = np.median(np.diff(t)), float(t[0])
    windows, rejected = [], []
    for epoch in range(int(np.floor((t.min()-t0)/P)), int(np.ceil((t.max()-t0)/P))+1):
        tc = t0 + epoch * P
        half = 2.0 * T_dur
        mask = (t >= tc-half) & (t <= tc+half)
        tw, fw, ew = t[mask], flux[mask], flux_err[mask]
        expected = max(1, int(np.floor(2*half/cadence)) + 1)
        completeness = min(1.0, len(tw)/expected)
        reasons = []
        if len(tw) < 5:
            reasons.append("too few samples")
        else:
            if tw[0] > tc-half+cadence: reasons.append("left edge incomplete")
            if tw[-1] < tc+half-cadence: reasons.append("right edge incomplete")
            if np.max(np.diff(tw)) > gap_cadences*cadence: reasons.append("large data gap")
        if completeness < completeness_min: reasons.append("below 90% completeness")
        if reasons:
            rejected.append((epoch, reasons))
            continue
        x = tw-tc
        oot = np.abs(x) > mask_factor*T_dur
        if np.count_nonzero(oot) < 3:
            rejected.append((epoch, ["insufficient out-of-transit baseline samples"]))
            continue
        coeff = np.polyfit(x[oot], fw[oot], 2)
        baseline = np.polyval(coeff, x)
        if np.any(~np.isfinite(baseline)) or np.any(baseline <= 0):
            rejected.append((epoch, ["invalid baseline fit"]))
            continue
        fn, en = fw/baseline, ew/baseline
        residual = fn[oot] - np.polyval(np.polyfit(x[oot], fn[oot], 2), x[oot])
        sigma = 1.4826*np.median(np.abs(residual-np.median(residual)))
        if not np.isfinite(sigma) or sigma <= 0:
            sigma = np.std(residual, ddof=1)
        if not np.isfinite(sigma) or sigma <= 0:
            sigma = float(np.median(en[oot]))
        if not np.isfinite(sigma) or sigma <= 0:
            rejected.append((epoch, ["invalid out-of-transit scatter"]))
            continue
        windows.append({"epoch": int(epoch), "t": tw, "flux": fn, "flux_err": en,
                        "predicted_tc": tc, "t_ref": t_ref, "sigma": float(sigma),
                        "completeness": completeness, "oot_mask": oot})
    cut_transit_windows.last_rejections = rejected
    for epoch, reasons in rejected:
        print(f"Rejected epoch {epoch}: {', '.join(reasons)}")
    if windows:
        fig, axes = plt.subplots(1, len(windows), figsize=(4*len(windows), 3), squeeze=False)
        for ax, w in zip(axes.flat, windows):
            ax.plot(w["t"]-w["predicted_tc"], w["flux"], ".")
            ax.set_title(f"Epoch {w['epoch']}")
        plt.tight_layout(); plt.show()
    else:
        print("No transit windows passed the cuts.")
    return windows

cut_transit_windows.last_rejections = []
def log_posterior_global(params, windows, P_guess):
    if len(params) != 6 or not windows or not np.all(np.isfinite(params)):
        return -np.inf
    t0, P, H, depth, T_dur, T_flat = params
    t_ref = min(w.get("t_ref", w["t"][0]) for w in windows)
    if not (0.5*P_guess < P < 2.0*P_guess and t_ref <= t0 < t_ref+P):
        return -np.inf
    if not (0.5 < H < 1.5 and 0 < depth < H and 0 < T_dur < 0.5*P and 0 <= T_flat <= T_dur):
        return -np.inf
    total = 0.0
    for w in windows:
        err = np.sqrt(np.asarray(w["flux_err"])**2 + float(w["sigma"])**2)
        ll = log_likelihood_ta(params, w["t"], w["flux"], err)
        if not np.isfinite(ll): return -np.inf
        total += ll
    return float(total)


def global_planet_fit(windows, P, t0, depth, T_dur, T_flat,
                      n_walkers=32, n_burn=1000, n_steps=3000, seed=None):
    if not windows:
        raise ValueError("No accepted transit windows.")
    rng_local = np.random.default_rng(seed)
    t_ref = min(w.get("t_ref", w["t"][0]) for w in windows)
    t0 = t_ref + (t0-t_ref) % P
    theta0 = np.array([t0, P, 1.0, depth, T_dur, T_flat])
    scales = np.array([1e-4, P*1e-4, 1e-4, max(depth*0.02, 1e-7), 1e-4, 1e-4])
    log_prob = lambda p: log_posterior_global(p, windows, P)
    pos = np.empty((n_walkers, 6))
    for i in range(n_walkers):
        for _ in range(10000):
            trial = theta0 + scales*rng_local.normal(size=6)
            if np.isfinite(log_prob(trial)):
                pos[i] = trial; break
        else:
            raise ValueError("Could not initialize valid global-fit walkers.")
    sampler = emcee.EnsembleSampler(n_walkers, 6, log_prob)
    state = sampler.run_mcmc(pos, n_burn, progress=True)
    try:
        tau = sampler.get_autocorr_time(quiet=True)
        if not np.all(np.isfinite(tau)): raise ValueError("non-finite autocorrelation time")
        n_steps = max(n_steps, int(50*np.max(tau)))
        burn = int(2*np.max(tau))
    except (emcee.autocorr.AutocorrError, ValueError):
        warnings.warn("Autocorrelation time unavailable; using requested chain length.")
        tau, burn = np.full(6, np.nan), n_burn//2
    sampler.run_mcmc(state, n_steps, progress=True)
    chain = sampler.get_chain(discard=min(burn, sampler.iteration-1), flat=True)
    ess = len(chain) / max(1.0, np.nanmax(tau) if np.any(np.isfinite(tau)) else 1.0)
    print("Autocorrelation times:", tau)
    print("Burn-in:", burn, "Effective sample size (approx.):", ess)
    return sampler

def fit_transits(windows, P, t0, depth, T_dur, T_flat,
                 n_walkers=24, n_steps=2000, seed=None):
    rng_local = np.random.default_rng(seed)
    results, flat_fraction = [], T_flat/T_dur
    for w in windows:
        t, flux, err = w["t"], w["flux"], np.sqrt(w["flux_err"]**2+w["sigma"]**2)
        tc0, epoch = w["predicted_tc"], w["epoch"]
        def log_prob(p):
            tc, dur, H = p
            flat = flat_fraction*dur
            if not (tc0-0.5*P < tc < tc0+0.5*P and 0.5*T_dur < dur < 1.5*T_dur and 0.5 < H < 1.5):
                return -np.inf
            return log_likelihood_ta([tc, P, H, depth, dur, flat], t, flux, err)
        start, scale = np.array([tc0, T_dur, 1.0]), np.array([1e-4, 1e-3, 1e-4])
        pos = np.array([start+scale*rng_local.normal(size=3) for _ in range(n_walkers)])
        for i in range(n_walkers):
            tries = 0
            while not np.isfinite(log_prob(pos[i])) and tries < 10000:
                pos[i] = start+scale*rng_local.normal(size=3); tries += 1
            if tries == 10000: raise ValueError(f"Could not initialize epoch {epoch}.")
        sampler = emcee.EnsembleSampler(n_walkers, 3, log_prob)
        sampler.run_mcmc(pos, n_steps, progress=False)
        try:
            tau = sampler.get_autocorr_time(quiet=True)
            burn = min(int(2*np.max(tau)), n_steps//2)
        except (emcee.autocorr.AutocorrError, ValueError):
            tau, burn = np.full(3, np.nan), n_steps//2
        chain = sampler.get_chain(discard=burn, flat=True)
        tc, dur, Hmed = np.median(chain, axis=0)
        flags = []
        if not np.all(np.isfinite(tau)): flags.append("convergence unclear")
        if np.min(chain[:,1]) < 0.52*T_dur or np.max(chain[:,1]) > 1.48*T_dur: flags.append("duration near prior limit")
        if np.min(chain[:,0]) < tc0-0.48*P or np.max(chain[:,0]) > tc0+0.48*P: flags.append("transit time near prior limit")
        near = np.abs(t-tc0) < 0.75*T_dur
        if np.count_nonzero(near)>2 and np.max(np.diff(t[near])) > 3*np.median(np.diff(t)): flags.append("gap near transit")
        results.append({"epoch": int(epoch), "tc": float(tc), "tc_err": float(np.std(chain[:,0],ddof=1)),
                        "T_dur": float(dur), "T_dur_err": float(np.std(chain[:,1],ddof=1)),
                        "H": float(Hmed), "T_flat": float(flat_fraction*dur), "flags": flags})
    if not results: raise ValueError("No individual transit fits were produced.")
    epochs = np.array([r["epoch"] for r in results], dtype=float)
    times = np.array([r["tc"] for r in results])
    slope, intercept = np.polyfit(epochs, times, 1)
    mean_dur = np.mean([r["T_dur"] for r in results])
    for r in results:
        r["TTV"] = r["tc"]-(intercept+slope*r["epoch"])
        r["TDV"] = r["T_dur"]-mean_dur
        if r["flags"]: print(f"Epoch {r['epoch']} flags: {', '.join(r['flags'])}")
    print(f"Refitted ephemeris: t0={intercept:.9g}, P={slope:.9g}")
    epochs = np.array([r["epoch"] for r in results])
    fig, ax = plt.subplots(2,1,figsize=(9,7))
    ax[0].errorbar(epochs,[r["TTV"] for r in results],yerr=[r["tc_err"] for r in results],fmt="o")
    ax[0].axhline(0,ls="--"); ax[0].set_ylabel("TTV (days)")
    ax[1].errorbar(epochs,[r["TDV"] for r in results],yerr=[r["T_dur_err"] for r in results],fmt="o")
    ax[1].axhline(0,ls="--"); ax[1].set_ylabel("TDV (days)"); ax[1].set_xlabel("Epoch")
    plt.tight_layout(); plt.show()
    return results
def periodogram(results, n_shuffle=1000, seed=None, fap_threshold=0.01,
                phase_tolerance_deg=30.0):
    from astropy.timeseries import LombScargle
    if len(results) < 6: raise ValueError("At least six transit timings are recommended.")
    rng_local = np.random.default_rng(seed)
    epoch = np.array([r["epoch"] for r in results],float)
    ttv = np.array([r["TTV"] for r in results]); tdv = np.array([r["TDV"] for r in results])
    et = np.array([r["tc_err"] for r in results]); ed = np.array([r["T_dur_err"] for r in results])
    freq = np.linspace(1/max(2,np.ptp(epoch)),0.5,5000)
    ls_t, ls_d = LombScargle(epoch,ttv,et), LombScargle(epoch,tdv,ed)
    pt, pd = ls_t.power(freq), ls_d.power(freq)
    score = pt/max(np.max(pt),1e-30)+pd/max(np.max(pd),1e-30)
    f = freq[np.argmax(score)]
    def sine(y, e):
        w = 1/np.maximum(e,1e-15)**2; a=2*np.pi*f
        X=np.column_stack((np.sin(a*epoch),np.cos(a*epoch),np.ones(len(epoch))))
        c=np.linalg.lstsq(X.T@(w[:,None]*X),X.T@(w*y),rcond=None)[0]
        return np.hypot(c[0],c[1]), np.arctan2(c[1],c[0])
    at, ph_t = sine(ttv,et); ad, ph_d = sine(tdv,ed)
    phase = np.degrees((ph_d-ph_t+np.pi)%(2*np.pi)-np.pi)
    ratio = ad/at if at>0 else np.nan
    pm = 2*np.pi*np.mean([r["T_dur"] for r in results])*at/ad if ad>0 else np.nan
    def shuffle_fap(y,e,observed):
        maxima=[np.max(LombScargle(epoch,rng_local.permutation(y),e).power(freq)) for _ in range(n_shuffle)]
        return (1+np.count_nonzero(np.asarray(maxima)>=observed))/(n_shuffle+1)
    ft, fd = shuffle_fap(ttv,et,np.max(pt)), shuffle_fap(tdv,ed,np.max(pd))
    def aliases(power):
        chosen=[]
        for k in np.argsort(power)[::-1]:
            if all(abs(k-j)>10 for j in chosen): chosen.append(int(k))
            if len(chosen)==5: break
        return [1/freq[k] for k in chosen]
    candidate = ft<fap_threshold and fd<fap_threshold and abs(abs(phase)-90)<=phase_tolerance_deg
    fig,ax=plt.subplots(2,1,figsize=(9,7),sharex=True)
    ax[0].plot(1/freq,pt); ax[0].axvline(1/f,ls="--"); ax[0].set_ylabel("TTV power")
    ax[1].plot(1/freq,pd); ax[1].axvline(1/f,ls="--"); ax[1].set_ylabel("TDV power"); ax[1].set_xlabel("Period (epochs)")
    plt.tight_layout(); plt.show()
    print("Shared period (epochs):",1/f,"phase offset (deg):",phase)
    print("TTV/TDV amplitudes:",at,ad,"amplitude ratio:",ratio,"Eq. 4 moon period (days):",pm)
    print("Shuffle FAPs:",ft,fd,"candidate:",candidate)
    return {"shared_period_epochs":1/f,"TTV_amplitude":at,"TDV_amplitude":ad,
            "phase_offset_deg":phase,"amplitude_ratio":ratio,"P_moon_days":pm,
            "TTV_FAP":ft,"TDV_FAP":fd,"detection_candidate":candidate,
            "TTV_alias_periods":aliases(pt),"TDV_alias_periods":aliases(pd)}


def moon_hill_period_limit(P_planet_days, M_star_kg, M_planet_kg, hill_fraction=0.5):
    Psec=P_planet_days*DAY_S
    ap=(G_SI*(M_star_kg+M_planet_kg)*Psec**2/(4*np.pi**2))**(1/3)
    rh=ap*(M_planet_kg/(3*M_star_kg))**(1/3)
    am=hill_fraction*rh
    return 2*np.pi*np.sqrt(am**3/(G_SI*M_planet_kg))/DAY_S


def physical_moon_amplitudes(M_moon_kg,M_planet_kg,M_star_kg,P_planet_days,P_moon_days,T_dur):
    pp,pm=P_planet_days*DAY_S,P_moon_days*DAY_S
    ap=(G_SI*(M_star_kg+M_planet_kg)*pp**2/(4*np.pi**2))**(1/3)
    am=(G_SI*(M_planet_kg+M_moon_kg)*pm**2/(4*np.pi**2))**(1/3)
    f=M_moon_kg/(M_moon_kg+M_planet_kg)
    return f*am*P_planet_days/(2*np.pi*ap), f*(am/ap)*(P_planet_days/P_moon_days)*T_dur


def injection_recovery(t,flux,flux_err,P,t0,depth,T_dur,T_flat,moon_masses,moon_periods,
                       run_pipeline,M_planet_kg,M_star_kg,n_trials=100,seed=None,
                       hill_fraction=0.5,no_moon_trials=100):
    rng_local=np.random.default_rng(seed)
    if n_trials<100: warnings.warn("Use at least 100 trials per grid cell.")
    pmax=moon_hill_period_limit(P,M_star_kg,M_planet_kg,hill_fraction)
    masses,periods=np.asarray(moon_masses),np.asarray(moon_periods)
    recovery=np.full((len(masses),len(periods)),np.nan)
    epochs=range(int(np.floor((np.min(t)-t0)/P)),int(np.ceil((np.max(t)-t0)/P))+1)
    planet=transit_model(t,t0,P,1.0,depth,T_dur,T_flat)
    residual=np.asarray(flux)-planet
    false_positives=sum(bool(run_pipeline(t,planet+rng_local.permutation(residual),flux_err)) for _ in range(no_moon_trials))
    for i,mass in enumerate(masses):
        for j,pm in enumerate(periods):
            if pm<=0 or pm>pmax: continue
            at,ad=physical_moon_amplitudes(mass,M_planet_kg,M_star_kg,P,pm,T_dur)
            detected=0
            for _ in range(n_trials):
                phase=rng_local.uniform(0,2*np.pi); injected=np.asarray(flux).copy()
                for n in epochs:
                    angle=2*np.pi*n*P/pm+phase
                    ttv,tdv=at*np.sin(angle),ad*np.cos(angle)
                    dur=max(0.5*T_dur,T_dur+tdv); flat=(T_flat/T_dur)*dur
                    mask=np.abs(np.asarray(t)-(t0+n*P))<2*T_dur
                    old=transit_model(np.asarray(t)[mask],t0+n*P,P,1.0,depth,T_dur,T_flat)
                    new=transit_model(np.asarray(t)[mask],t0+n*P+ttv,P,1.0,depth,dur,flat)
                    injected[mask]+=new-old
                detected+=bool(run_pipeline(t,injected,flux_err))
            recovery[i,j]=detected/n_trials
    fig,ax=plt.subplots(figsize=(8,6))
    mesh=ax.pcolormesh(periods,masses,recovery,shading="auto")
    if len(periods)>1 and np.all(periods>0) and np.allclose(np.diff(np.log10(periods)),np.diff(np.log10(periods))[0]): ax.set_xscale("log")
    if len(masses)>1 and np.all(masses>0) and np.allclose(np.diff(np.log10(masses)),np.diff(np.log10(masses))[0]): ax.set_yscale("log")
    fig.colorbar(mesh,ax=ax,label="Recovery fraction")
    ax.set_xlabel("Moon orbital period (days)"); ax.set_ylabel("Moon mass (kg)")
    plt.tight_layout(); plt.show()
    fpr=false_positives/max(1,no_moon_trials)
    print("Hill-stable maximum moon period (days):",pmax,"No-moon false-positive rate:",fpr)
    return {"recovery":recovery,"false_positive_rate":fpr,"hill_period_max_days":pmax}
def plot_corner(sampler, burn_in=1000, param_names=None):
    import corner
