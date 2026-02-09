"""
Solar panel annual energy + optimal tilt computations for 3 locations.

Model (consistent with your derivations):
- Solar elevation:  sin(alpha) = sin(phi)sin(delta) + cos(phi)cos(delta)cos(H)
- Daily energy (normalized, I0=1 by default):
    E(beta, n) = ∫_{-Hs(n)}^{Hs(n)} I0 * max(0, sin(alpha(H,n) + beta)) dH
- Daily optimal tilt condition (when max doesn't change regime; still used as computed target):
    A(n) = ∫ cos(alpha(H,n)) dH
    B(n) = ∫ sin(alpha(H,n)) dH
    beta_opt(n) = atan2(A(n), B(n))
- Annual fixed optimal tilt:
    beta_year_opt = atan2(sum_n A(n), sum_n B(n))

All angles internally in radians. Outputs in degrees where appropriate.
"""

from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta


# ----------------------------
# Numerics: Simpson's rule
# ----------------------------
def simpson_integrate(y: np.ndarray, x: np.ndarray) -> float:
    """
    Composite Simpson's rule for equally spaced x.
    Requires odd number of points (even number of subintervals).
    """
    n = len(x)
    if n < 3 or (n % 2 == 0):
        raise ValueError("Simpson integration requires an odd number of points >= 3.")
    dx = x[1] - x[0]
    if not np.allclose(np.diff(x), dx, rtol=1e-7, atol=1e-12):
        raise ValueError("x must be equally spaced for this Simpson implementation.")
    return (dx / 3.0) * (y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2]))


# ----------------------------
# Solar geometry helpers
# ----------------------------
def deg2rad(deg: float) -> float:
    return deg * math.pi / 180.0

def rad2deg(rad: float) -> float:
    return rad * 180.0 / math.pi

def declination_cooper(day_n: int) -> float:
    """
    Solar declination δ(n) in radians using the common Cooper approximation:
    δ = 23.45° * sin( 360° * (284 + n) / 365 )
    """
    return deg2rad(23.45) * math.sin(deg2rad(360.0 * (284.0 + day_n) / 365.0))

def half_daylight_hour_angle(phi: float, delta: float) -> float:
    """
    Compute Hs from: cos(Hs) = -tan(phi) * tan(delta)

    Returns Hs in radians in [0, pi].
    Handles polar day/night by clamping:
      - If cosHs <= -1 -> Hs = pi (24h daylight)
      - If cosHs >= +1 -> Hs = 0  (no daylight)
    """
    # Compute cosHs
    cosHs = -math.tan(phi) * math.tan(delta)

    if cosHs <= -1.0:
        return math.pi
    if cosHs >= 1.0:
        return 0.0
    return math.acos(cosHs)

def solar_elevation_alpha(phi: float, delta: float, H: np.ndarray) -> np.ndarray:
    """
    alpha(H) from:
      sin(alpha) = sin(phi)sin(delta) + cos(phi)cos(delta)cos(H)
    alpha in [-pi/2, pi/2] via arcsin.
    """
    s = math.sin(phi) * math.sin(delta) + math.cos(phi) * math.cos(delta) * np.cos(H)
    # Numerical safety
    s = np.clip(s, -1.0, 1.0)
    return np.arcsin(s)


# ----------------------------
# Energy + A/B integrals
# ----------------------------
def compute_daily_integrals(
    phi: float,
    day_n: int,
    I0: float = 1.0,
    n_samples: int = 2001  # must be odd for Simpson
) -> Tuple[float, float, float, float]:
    """
    Returns (Hs, A(n), B(n), E(beta_opt(n), n)) for a given day.
    Also computes beta_opt(n) internally to evaluate energy at daily-opt tilt.

    If Hs == 0 (no daylight), returns zeros for A,B,E.
    """
    delta = declination_cooper(day_n)
    Hs = half_daylight_hour_angle(phi, delta)

    if Hs <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0

    # Build H grid for Simpson on [-Hs, Hs]
    if n_samples % 2 == 0:
        n_samples += 1
    H = np.linspace(-Hs, Hs, n_samples)

    alpha = solar_elevation_alpha(phi, delta, H)

    # A(n) and B(n)
    A = simpson_integrate(np.cos(alpha), H)
    B = simpson_integrate(np.sin(alpha), H)

    # Daily-opt tilt from your derived condition for sin(alpha+beta) energy model
    beta_opt = math.atan2(A, B)

    # Daily energy at beta_opt (using your max{0, sin(alpha+beta)})
    eff = np.sin(alpha + beta_opt)
    eff = np.maximum(0.0, eff)
    E = I0 * simpson_integrate(eff, H)

    return Hs, A, B, E

def daily_energy(phi: float, day_n: int, beta: float, I0: float = 1.0, n_samples: int = 2001) -> float:
    """
    Compute E(beta, n) = ∫ I0 * max(0, sin(alpha(H,n) + beta)) dH over daylight.
    """
    delta = declination_cooper(day_n)
    Hs = half_daylight_hour_angle(phi, delta)
    if Hs <= 1e-12:
        return 0.0

    if n_samples % 2 == 0:
        n_samples += 1
    H = np.linspace(-Hs, Hs, n_samples)
    alpha = solar_elevation_alpha(phi, delta, H)

    eff = np.sin(alpha + beta)
    eff = np.maximum(0.0, eff)
    return I0 * simpson_integrate(eff, H)


# ----------------------------
# Run for locations
# ----------------------------
@dataclass
class Location:
    name: str
    latitude_deg: float  # North positive, South negative

def compute_for_location(loc: Location, I0: float = 1.0, n_samples: int = 2001) -> Dict[str, float]:
    """
    Computes:
    - Annual energy if beta = latitude (rule-of-thumb)
    - Annual energy if beta is daily-optimized (upper-bound benchmark)
    - Year-optimal fixed tilt beta_year_opt and its annual energy
    """
    phi = deg2rad(loc.latitude_deg)

    A_sum = 0.0
    B_sum = 0.0
    annual_daily_opt_energy = 0.0

    # Precompute daywise A,B and daily-opt energy
    for n in range(1, 366):
        _, A, B, E_daily_opt = compute_daily_integrals(phi, n, I0=I0, n_samples=n_samples)
        A_sum += A
        B_sum += B
        annual_daily_opt_energy += E_daily_opt

    # Fixed-tilt: beta = |latitude| (absolute value for proper orientation in both hemispheres)
    beta_lat = abs(phi)  # Use absolute value - panels should always tilt toward the equator
    annual_beta_lat_energy = sum(daily_energy(phi, n, beta_lat, I0=I0, n_samples=n_samples) for n in range(1, 366))

    # Year-optimal fixed tilt from sums of A,B
    beta_year_opt = math.atan2(A_sum, B_sum)
    annual_beta_year_opt_energy = sum(daily_energy(phi, n, beta_year_opt, I0=I0, n_samples=n_samples) for n in range(1, 366))

    return {
        "latitude_deg": loc.latitude_deg,
        "beta_lat_deg": rad2deg(beta_lat),
        "E_year_beta_lat": annual_beta_lat_energy,
        "beta_year_opt_deg": rad2deg(beta_year_opt),
        "E_year_beta_year_opt": annual_beta_year_opt_energy,
        "E_year_daily_opt": annual_daily_opt_energy,
    }


def plot_energy_comparison(results: List[Tuple[str, Dict[str, float]]]):
    """Create bar chart comparing energy production for different tilt strategies."""
    locations = [name for name, _ in results]
    lat_energy = [res['E_year_beta_lat'] for _, res in results]
    opt_energy = [res['E_year_beta_year_opt'] for _, res in results]
    daily_energy = [res['E_year_daily_opt'] for _, res in results]
    
    x = np.arange(len(locations))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 8))
    bars1 = ax.bar(x - width, lat_energy, width, label='Tilt = Latitude', alpha=0.8, color='skyblue')
    bars2 = ax.bar(x, opt_energy, width, label='Year-Optimal Tilt', alpha=0.8, color='lightcoral')
    bars3 = ax.bar(x + width, daily_energy, width, label='Daily-Optimized Tilt', alpha=0.8, color='lightgreen')
    
    ax.set_xlabel('Location')
    ax.set_ylabel('Annual Energy Production (normalized)')
    ax.set_title('Solar Panel Annual Energy Production Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(locations)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)
    
    autolabel(bars1)
    autolabel(bars2)
    autolabel(bars3)
    
    plt.tight_layout()
    plt.savefig('c:/scratch/python/energy_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_optimal_tilt_comparison(results: List[Tuple[str, Dict[str, float]]]):
    """Create bar chart comparing optimal tilt angles."""
    locations = [name for name, _ in results]
    lat_angles = [res['beta_lat_deg'] for _, res in results]
    opt_angles = [res['beta_year_opt_deg'] for _, res in results]
    
    x = np.arange(len(locations))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, lat_angles, width, label='Latitude Angle', alpha=0.8, color='orange')
    bars2 = ax.bar(x + width/2, opt_angles, width, label='Year-Optimal Angle', alpha=0.8, color='purple')
    
    ax.set_xlabel('Location')
    ax.set_ylabel('Tilt Angle (degrees)')
    ax.set_title('Solar Panel Tilt Angles: Latitude vs Year-Optimal')
    ax.set_xticks(x)
    ax.set_xticklabels(locations)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}°',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)
    
    autolabel(bars1)
    autolabel(bars2)
    
    plt.tight_layout()
    plt.savefig('c:/scratch/python/tilt_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_seasonal_tilt_patterns(locations: List[Location], I0: float = 1.0, n_samples: int = 2001):
    """Analyze and explain seasonal tilt patterns for all locations."""
    print("=== DETAILED SEASONAL TILT ANALYSIS ===\n")
    
    # Key dates for analysis
    key_dates = {
        'Winter Solstice': 355,  # Dec 21
        'Spring Equinox': 80,    # Mar 21  
        'Summer Solstice': 172,  # Jun 21
        'Fall Equinox': 266      # Sep 23
    }
    
    for loc in locations:
        phi = deg2rad(loc.latitude_deg)
        print(f"--- {loc.name} (Latitude: {loc.latitude_deg:.2f}°) ---")
        
        # Calculate tilt angles for key dates
        for season, day_n in key_dates.items():
            delta = declination_cooper(day_n)
            _, A, B, _ = compute_daily_integrals(phi, day_n, I0=I0, n_samples=n_samples)
            beta_opt = rad2deg(math.atan2(A, B))
            
            print(f"  {season:15} (day {day_n:3d}): δ={rad2deg(delta):5.1f}°, β_opt={beta_opt:5.1f}°")
        
        # Calculate full year statistics
        daily_tilts = []
        declinations = []
        for n in range(1, 366):
            delta = declination_cooper(n)
            _, A, B, _ = compute_daily_integrals(phi, n, I0=I0, n_samples=n_samples)
            beta_opt = math.atan2(A, B)
            daily_tilts.append(rad2deg(beta_opt))
            declinations.append(rad2deg(delta))
        
        min_tilt = min(daily_tilts)
        max_tilt = max(daily_tilts)
        range_tilt = max_tilt - min_tilt
        
        print(f"  Annual Summary: Range = {range_tilt:.1f}° ({min_tilt:.1f}° to {max_tilt:.1f}°)")
        print(f"  Declination varies from {min(declinations):.1f}° to {max(declinations):.1f}° (range: {max(declinations)-min(declinations):.1f}°)")
        print()

def plot_daily_optimal_tilt_all_locations(locations: List[Location], I0: float = 1.0, n_samples: int = 2001):
    """Plot daily optimal tilt angles throughout the year for all locations on one graph."""
    days = list(range(1, 366))
    dates = [datetime(2024, 1, 1) + timedelta(days=n-1) for n in days]
    
    colors = ['red', 'blue', 'green', 'orange', 'purple']  # Colors for different locations
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    for i, location in enumerate(locations):
        phi = deg2rad(location.latitude_deg)
        daily_tilts = []
        
        for n in days:
            _, A, B, E = compute_daily_integrals(phi, n, I0=I0, n_samples=n_samples)
            beta_opt = math.atan2(A, B)
            daily_tilts.append(rad2deg(beta_opt))
        
        ax.plot(dates, daily_tilts, linewidth=2.5, color=colors[i % len(colors)], 
                label=f'{location.name} (lat: {location.latitude_deg:.1f}°)', alpha=0.8)
    
    ax.set_xlabel('Month', fontsize=12)
    ax.set_ylabel('Optimal Tilt Angle (degrees)', fontsize=12)
    ax.set_title('Daily Optimal Tilt Angles Throughout the Year - All Locations', fontsize=14, pad=20)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11, loc='best')
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    
    # Add horizontal line for reference (e.g., latitude angle)
    for i, location in enumerate(locations):
        ax.axhline(y=location.latitude_deg, color=colors[i % len(colors)], 
                   linestyle='--', alpha=0.5, linewidth=1)
    
    plt.tight_layout()
    plt.savefig('c:/scratch/python/daily_optimal_tilt_all_locations.png', 
                dpi=300, bbox_inches='tight')
    plt.show()

def plot_daily_energy_all_locations(locations: List[Location], I0: float = 1.0, n_samples: int = 2001):
    """Plot daily energy production at optimal tilt throughout the year for all locations."""
    days = list(range(1, 366))
    dates = [datetime(2024, 1, 1) + timedelta(days=n-1) for n in days]
    
    colors = ['red', 'blue', 'green', 'orange', 'purple']  # Colors for different locations
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    for i, location in enumerate(locations):
        phi = deg2rad(location.latitude_deg)
        daily_energies = []
        
        for n in days:
            _, A, B, E = compute_daily_integrals(phi, n, I0=I0, n_samples=n_samples)
            daily_energies.append(E)
        
        ax.plot(dates, daily_energies, linewidth=2.5, color=colors[i % len(colors)], 
                label=f'{location.name} (lat: {location.latitude_deg:.1f}°)', alpha=0.8)
    
    ax.set_xlabel('Month', fontsize=12)
    ax.set_ylabel('Daily Energy Production (normalized)', fontsize=12)
    ax.set_title('Daily Energy Production at Optimal Tilt Throughout the Year - All Locations', fontsize=14, pad=20)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11, loc='best')
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    
    plt.tight_layout()
    plt.savefig('c:/scratch/python/daily_energy_all_locations.png', 
                dpi=300, bbox_inches='tight')
    plt.show()

def plot_energy_improvement(results: List[Tuple[str, Dict[str, float]]]):
    """Plot percentage improvement of optimal strategies over latitude tilt."""
    locations = [name for name, _ in results]
    
    opt_improvement = []
    daily_improvement = []
    
    for _, res in results:
        lat_energy = res['E_year_beta_lat']
        opt_energy = res['E_year_beta_year_opt']
        daily_energy = res['E_year_daily_opt']
        
        opt_imp = ((opt_energy - lat_energy) / lat_energy) * 100
        daily_imp = ((daily_energy - lat_energy) / lat_energy) * 100
        
        opt_improvement.append(opt_imp)
        daily_improvement.append(daily_imp)
    
    x = np.arange(len(locations))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, opt_improvement, width, label='Year-Optimal vs Latitude', alpha=0.8, color='gold')
    bars2 = ax.bar(x + width/2, daily_improvement, width, label='Daily-Optimal vs Latitude', alpha=0.8, color='darkgreen')
    
    ax.set_xlabel('Location')
    ax.set_ylabel('Energy Improvement (%)')
    ax.set_title('Energy Production Improvement Over Latitude Tilt Strategy')
    ax.set_xticks(x)
    ax.set_xticklabels(locations)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)
    
    autolabel(bars1)
    autolabel(bars2)
    
    plt.tight_layout()
    plt.savefig('c:/scratch/python/energy_improvement.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    locations = [
        Location("Bhadrachalam", 17.72),
        Location("Washington, D.C.", 38.91),
        Location("Sydney", -33.87),
    ]

    # I0 is a scaling constant here. Keep I0=1 for normalized comparisons.
    I0 = 1.0

    # Increase n_samples for higher accuracy (must be odd).
    n_samples = 2001

    results = []
    for loc in locations:
        res = compute_for_location(loc, I0=I0, n_samples=n_samples)
        results.append((loc.name, res))

    # Print summary
    print("\n=== Annual Energy & Optimal Tilt Summary (normalized I0=1) ===\n")
    for name, r in results:
        print(f"{name} (latitude = {r['latitude_deg']:.2f}°)")
        print(f"  Fixed tilt beta=latitude: beta = {r['beta_lat_deg']:.2f}°,  E_year = {r['E_year_beta_lat']:.6f}")
        print(f"  Year-opt fixed tilt:      beta = {r['beta_year_opt_deg']:.2f}°,  E_year = {r['E_year_beta_year_opt']:.6f}")
        print(f"  Daily-optimized tilt:     (varies daily),     E_year = {r['E_year_daily_opt']:.6f}")
        print()

    print("\n=== Generating Graphical Representations ===\n")
    
    # First, let's analyze the daily optimal tilt ranges for each location
    print("Daily Optimal Tilt Angle Analysis:")
    print("-" * 50)
    for loc in locations:
        phi = deg2rad(loc.latitude_deg)
        daily_tilts = []
        
        for n in range(1, 366):
            _, A, B, _ = compute_daily_integrals(phi, n, I0=I0, n_samples=n_samples)
            beta_opt = math.atan2(A, B)
            daily_tilts.append(rad2deg(beta_opt))
        
        min_tilt = min(daily_tilts)
        max_tilt = max(daily_tilts)
        range_tilt = max_tilt - min_tilt
        avg_tilt = sum(daily_tilts) / len(daily_tilts)
        
        print(f"{loc.name} (lat: {loc.latitude_deg:.2f}°):")
        print(f"  Daily tilt range: {min_tilt:.1f}° to {max_tilt:.1f}° (range: {range_tilt:.1f}°)")
        print(f"  Average daily tilt: {avg_tilt:.1f}°")
        print(f"  Year-optimal fixed tilt: {rad2deg(math.atan2(sum([compute_daily_integrals(phi, n, I0=I0, n_samples=n_samples)[1] for n in range(1, 366)]), sum([compute_daily_integrals(phi, n, I0=I0, n_samples=n_samples)[2] for n in range(1, 366)]))):.1f}°")
        print()
    
    # Generate all plots
    print("1. Creating energy production comparison chart...")
    plot_energy_comparison(results)
    
    print("2. Creating optimal tilt angle comparison chart...")
    plot_optimal_tilt_comparison(results)
    
    print("3. Creating energy improvement comparison chart...")
    plot_energy_improvement(results)
    
    print("4. Creating unified daily optimal tilt chart for all locations...")
    plot_daily_optimal_tilt_all_locations(locations, I0=I0, n_samples=n_samples)
    
    print("5. Creating unified daily energy production chart for all locations...")
    plot_daily_energy_all_locations(locations, I0=I0, n_samples=n_samples)
    
    print("\n6. Performing detailed seasonal tilt analysis...")
    analyze_seasonal_tilt_patterns(locations, I0=I0, n_samples=n_samples)
    
    print("\nAll charts have been generated and saved to c:/scratch/python/")
    print("Chart files created:")
    print("  - energy_comparison.png")
    print("  - tilt_comparison.png")
    print("  - energy_improvement.png")
    print("  - daily_optimal_tilt_all_locations.png")
    print("  - daily_energy_all_locations.png")

if __name__ == "__main__":
    main()
