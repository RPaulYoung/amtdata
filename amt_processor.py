"""
Simple AMT WAV Processor for 700m Depth Investigation
Optimized for large files with minimal memory usage
"""

import numpy as np
import scipy.io.wavfile as wavfile
from scipy import signal
import matplotlib.pyplot as plt
import os

def load_wav_file(filepath, max_duration=120):
    """
    Load a dual-channel WAV file, trimming if necessary
    
    Parameters:
    -----------
    filepath : str
        Path to WAV file
    max_duration : float
        Maximum duration in seconds to load
    
    Returns:
    --------
    sample_rate, channel_1, channel_2, was_trimmed
    """
    print(f"\n{'='*60}")
    print(f"Loading: {os.path.basename(filepath)}")
    print(f"{'='*60}")
    
    # Read file
    sample_rate, audio_data = wavfile.read(filepath)
    
    # Check if stereo
    if len(audio_data.shape) != 2 or audio_data.shape[1] != 2:
        raise ValueError("WAV file must be dual-channel (stereo)")
    
    # Calculate trimming
    max_samples = int(max_duration * sample_rate)
    original_samples = audio_data.shape[0]
    was_trimmed = original_samples > max_samples
    
    if was_trimmed:
        audio_data = audio_data[:max_samples, :]
        print(f"⚠️  File trimmed from {original_samples/sample_rate:.1f}s to {max_duration}s")
    
    # Separate channels
    channel_1 = audio_data[:, 0].astype(float)
    channel_2 = audio_data[:, 1].astype(float)
    
    # Normalize if integer format
    if audio_data.dtype in [np.int16, np.int32]:
        max_val = np.iinfo(audio_data.dtype).max
        channel_1 /= max_val
        channel_2 /= max_val
    
    duration = len(channel_1) / sample_rate
    
    print(f"✓ Sample Rate: {sample_rate} Hz")
    print(f"✓ Duration: {duration:.2f} seconds")
    print(f"✓ Samples: {len(channel_1):,}")
    print(f"✓ Channel 1 range: [{channel_1.min():.4f}, {channel_1.max():.4f}]")
    print(f"✓ Channel 2 range: [{channel_2.min():.4f}, {channel_2.max():.4f}]")
    
    return sample_rate, channel_1, channel_2, was_trimmed


def calculate_depth_requirements(target_depth=700, resistivity=100):
    """
    Calculate minimum frequency needed for target depth
    
    Skin depth formula: δ = 503 * sqrt(ρ/f)
    Where: δ = depth (m), ρ = resistivity (Ω·m), f = frequency (Hz)
    
    Parameters:
    -----------
    target_depth : float
        Target investigation depth in meters
    resistivity : float
        Assumed earth resistivity in Ω·m
    
    Returns:
    --------
    min_frequency : float
        Minimum frequency needed (Hz)
    """
    # Solve for f: f = 503² * ρ / δ²
    min_freq = (503 ** 2 * resistivity) / (target_depth ** 2)
    
    print(f"\n{'='*60}")
    print(f"Depth Calculation for {target_depth}m")
    print(f"{'='*60}")
    print(f"Assumed Resistivity: {resistivity} Ω·m")
    print(f"Minimum Frequency Required: {min_freq:.2f} Hz")
    print(f"Recommended Frequency Range: {min_freq*0.5:.1f} Hz - 10,000 Hz")
    
    return min_freq


def compute_amt_welch(channel_1, channel_2, sample_rate, nperseg=1024, resistivity=100):
    """
    Compute AMT parameters using Welch's method (memory efficient)
    
    Parameters:
    -----------
    channel_1, channel_2 : array
        Time series data
    sample_rate : int
        Sample rate in Hz
    nperseg : int
        Length of each segment for Welch's method
    resistivity : float
        Assumed earth resistivity
    
    Returns:
    --------
    Dictionary with frequencies, impedance, apparent resistivity, phase, depths
    """
    print(f"\n{'='*60}")
    print("Computing AMT Parameters")
    print(f"{'='*60}")
    print(f"FFT Window Size: {nperseg}")
    print(f"Processing...")
    
    # Compute cross-spectral density (E x H*)
    frequencies, Pxy = signal.csd(
        channel_1, 
        channel_2,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=nperseg//2
    )
    
    # Compute auto-spectral density of channel 2 (H)
    _, Pyy = signal.welch(
        channel_2,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=nperseg//2
    )
    
    # Impedance Z = Pxy / Pyy
    epsilon = 1e-10
    Z = Pxy / (Pyy + epsilon)
    
    # Apparent resistivity (Cagniard formula)
    # ρ_a = |Z|² / (μ₀ * ω)
    # where μ₀ = 4π×10⁻⁷ H/m
    mu_0 = 4 * np.pi * 1e-7
    omega = 2 * np.pi * frequencies
    apparent_resistivity = np.abs(Z)**2 / (mu_0 * omega)
    
    # Phase in degrees
    phase = np.angle(Z, deg=True)
    
    # Calculate investigation depth for each frequency
    # δ = 503 * sqrt(ρ/f)
    depths = 503 * np.sqrt(resistivity / frequencies)
    
    print(f"✓ Computed {len(frequencies)} frequency points")
    print(f"✓ Frequency range: {frequencies[1]:.2f} - {frequencies[-1]:.1f} Hz")
    print(f"✓ Depth range: {depths[-1]:.1f} - {depths[1]:.1f} m")
    
    return {
        'frequencies': frequencies,
        'impedance': Z,
        'apparent_resistivity': apparent_resistivity,
        'phase': phase,
        'depths': depths,
        'resistivity_assumed': resistivity
    }


def plot_results(sample_rate, channel_1, channel_2, amt_data, target_depth=700, output_dir='amt_results'):
    """
    Create all plots and save them
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print("Creating Plots")
    print(f"{'='*60}")
    
    # 1. Time Series Plot
    print("Plotting time series...")
    time = np.arange(len(channel_1)) / sample_rate
    
    # Downsample for plotting if needed
    max_plot_points = 50000
    if len(time) > max_plot_points:
        step = len(time) // max_plot_points
        time_plot = time[::step]
        ch1_plot = channel_1[::step]
        ch2_plot = channel_2[::step]
    else:
        time_plot = time
        ch1_plot = channel_1
        ch2_plot = channel_2
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    ax1.plot(time_plot, ch1_plot, linewidth=0.5, color='#667eea')
    ax1.set_ylabel('Amplitude', fontsize=12)
    ax1.set_title('Channel 1 - Electric Field (Ex)', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(time_plot, ch2_plot, linewidth=0.5, color='#764ba2')
    ax2.set_xlabel('Time (seconds)', fontsize=12)
    ax2.set_ylabel('Amplitude', fontsize=12)
    ax2.set_title('Channel 2 - Magnetic Field (Hy)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/01_time_series.png', dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/01_time_series.png")
    plt.close()
    
    # 2. AMT Apparent Resistivity
    print("Plotting apparent resistivity...")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Filter to relevant frequencies (above minimum needed for target depth)
    min_freq = calculate_min_freq(target_depth, amt_data['resistivity_assumed'])
    mask = amt_data['frequencies'] >= min_freq * 0.5
    
    ax.loglog(amt_data['frequencies'][mask], amt_data['apparent_resistivity'][mask], 
              'o-', color='#667eea', linewidth=2, markersize=4)
    ax.set_xlabel('Frequency (Hz)', fontsize=12)
    ax.set_ylabel('Apparent Resistivity (Ω·m)', fontsize=12)
    ax.set_title('AMT Apparent Resistivity (Cagniard)', fontsize=14, fontweight='bold')
    ax.grid(True, which='both', alpha=0.3)
    ax.invert_xaxis()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/02_apparent_resistivity.png', dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/02_apparent_resistivity.png")
    plt.close()
    
    # 3. AMT Phase
    print("Plotting impedance phase...")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.semilogx(amt_data['frequencies'][mask], amt_data['phase'][mask], 
                'o-', color='#764ba2', linewidth=2, markersize=4)
    ax.set_xlabel('Frequency (Hz)', fontsize=12)
    ax.set_ylabel('Phase (degrees)', fontsize=12)
    ax.set_title('AMT Impedance Phase', fontsize=14, fontweight='bold')
    ax.set_ylim(-180, 180)
    ax.grid(True, alpha=0.3)
    ax.invert_xaxis()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/03_impedance_phase.png', dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/03_impedance_phase.png")
    plt.close()
    
    # 4. Investigation Depth vs Frequency
    print("Plotting investigation depth...")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.loglog(amt_data['frequencies'][mask], amt_data['depths'][mask], 
              'o-', color='#28a745', linewidth=2, markersize=4, label='Investigation Depth')
    ax.axhline(y=target_depth, color='red', linestyle='--', linewidth=2, 
               label=f'Target Depth ({target_depth}m)')
    ax.set_xlabel('Frequency (Hz)', fontsize=12)
    ax.set_ylabel('Investigation Depth (m)', fontsize=12)
    ax.set_title(f'Investigation Depth vs Frequency (ρ = {amt_data["resistivity_assumed"]} Ω·m)', 
                 fontsize=14, fontweight='bold')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=10)
    ax.invert_xaxis()
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/04_investigation_depth.png', dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/04_investigation_depth.png")
    plt.close()
    
    print(f"\n✓ All plots saved to: {output_dir}/")


def calculate_min_freq(depth, resistivity):
    """Helper to calculate minimum frequency"""
    return (503 ** 2 * resistivity) / (depth ** 2)


def export_results(amt_data, sample_rate, channel_1, channel_2, output_dir='amt_results'):
    """
    Export results to CSV files
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print("Exporting Data")
    print(f"{'='*60}")
    
    # Export AMT parameters
    amt_csv = f'{output_dir}/amt_parameters.csv'
    header = 'Frequency(Hz),Apparent_Resistivity(Ohm-m),Phase(deg),Investigation_Depth(m),Impedance_Real,Impedance_Imag'
    
    data = np.column_stack([
        amt_data['frequencies'],
        amt_data['apparent_resistivity'],
        amt_data['phase'],
        amt_data['depths'],
        amt_data['impedance'].real,
        amt_data['impedance'].imag
    ])
    
    np.savetxt(amt_csv, data, delimiter=',', header=header, comments='')
    print(f"✓ AMT parameters: {amt_csv}")
    
    # Export time series (downsampled if large)
    max_export_samples = 100000
    if len(channel_1) > max_export_samples:
        step = len(channel_1) // max_export_samples
        time_export = np.arange(0, len(channel_1), step) / sample_rate
        ch1_export = channel_1[::step]
        ch2_export = channel_2[::step]
        print(f"  (downsampled from {len(channel_1):,} to {len(ch1_export):,} samples)")
    else:
        time_export = np.arange(len(channel_1)) / sample_rate
        ch1_export = channel_1
        ch2_export = channel_2
    
    timeseries_csv = f'{output_dir}/time_series.csv'
    header = 'Time(s),Channel_1_Electric,Channel_2_Magnetic'
    
    data = np.column_stack([time_export, ch1_export, ch2_export])
    np.savetxt(timeseries_csv, data, delimiter=',', header=header, comments='')
    print(f"✓ Time series: {timeseries_csv}")


def process_amt_file(wav_filepath, max_duration=120, nperseg=1024, resistivity=100, 
                     target_depth=700, output_dir='amt_results'):
    """
    Complete AMT processing workflow
    
    Parameters:
    -----------
    wav_filepath : str
        Path to dual-channel WAV file
    max_duration : float
        Maximum duration to process (seconds)
    nperseg : int
        FFT window size (power of 2: 512, 1024, 2048)
    resistivity : float
        Assumed earth resistivity (Ω·m)
    target_depth : float
        Target investigation depth (m)
    output_dir : str
        Directory for output files
    """
    try:
        # Load file
        sample_rate, channel_1, channel_2, was_trimmed = load_wav_file(wav_filepath, max_duration)
        
        # Calculate depth requirements
        calculate_depth_requirements(target_depth, resistivity)
        
        # Compute AMT parameters
        amt_data = compute_amt_welch(channel_1, channel_2, sample_rate, nperseg, resistivity)
        
        # Create plots
        plot_results(sample_rate, channel_1, channel_2, amt_data, target_depth, output_dir)
        
        # Export data
        export_results(amt_data, sample_rate, channel_1, channel_2, output_dir)
        
        print(f"\n{'='*60}")
        print("✓ PROCESSING COMPLETE!")
        print(f"{'='*60}")
        print(f"Results saved to: {output_dir}/")
        print(f"\nFiles created:")
        print(f"  • 01_time_series.png")
        print(f"  • 02_apparent_resistivity.png")
        print(f"  • 03_impedance_phase.png")
        print(f"  • 04_investigation_depth.png")
        print(f"  • amt_parameters.csv")
        print(f"  • time_series.csv")
        
        return amt_data
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


# Example usage
if __name__ == "__main__":
    print("""
╔════════════════════════════════════════════════════════════╗
║     AMT WAV Processor - 700m Depth Investigation          ║
║     Optimized for Large Files                              ║
╚════════════════════════════════════════════════════════════╝
    
USAGE:
------
from amt_processor import process_amt_file

# Basic usage
process_amt_file('your_file.wav')

# Advanced usage
process_amt_file(
    wav_filepath='your_file.wav',
    max_duration=120,        # seconds
    nperseg=1024,           # FFT window size
    resistivity=100,        # Ω·m (earth resistivity)
    target_depth=700,       # meters
    output_dir='my_results' # output folder
)

RESISTIVITY GUIDE:
------------------
10 Ω·m   - Very Conductive (clay, saltwater)
50 Ω·m   - Conductive (wet sediments)
100 Ω·m  - Average (typical sediments)
500 Ω·m  - Resistive (dry rocks)
1000 Ω·m - Very Resistive (crystalline rocks)
    """)
