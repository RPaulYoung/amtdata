"""
Large WAV File Processor for AMT
Optimized for files 100+ MB

This script uses chunked processing and streaming to handle large files
without loading everything into memory at once.
"""

import numpy as np
import scipy.io.wavfile as wavfile
from scipy import signal
import matplotlib.pyplot as plt
import os
from datetime import datetime

class LargeWAVProcessor:
    """Process large WAV files efficiently with chunked reading"""
    
    def __init__(self, filepath):
        self.filepath = filepath
        self.sample_rate = None
        self.num_channels = None
        self.num_samples = None
        self.duration = None
        self.file_size_mb = os.path.getsize(filepath) / (1024 * 1024)
        
        print(f"\n{'='*70}")
        print(f"Large WAV File Processor")
        print(f"{'='*70}")
        print(f"File: {os.path.basename(filepath)}")
        print(f"Size: {self.file_size_mb:.1f} MB")
        
    def load_metadata(self):
        """Load just the metadata without reading all samples"""
        print("\n📋 Loading file metadata...")
        
        # Read just enough to get metadata
        self.sample_rate, data = wavfile.read(self.filepath, mmap_mode='r')
        
        if len(data.shape) == 2:
            self.num_samples, self.num_channels = data.shape
        else:
            self.num_samples = len(data)
            self.num_channels = 1
        
        self.duration = self.num_samples / self.sample_rate
        
        print(f"✓ Sample Rate: {self.sample_rate} Hz")
        print(f"✓ Channels: {self.num_channels}")
        print(f"✓ Duration: {self.duration:.2f} seconds")
        print(f"✓ Total Samples: {self.num_samples:,}")
        
        return self
    
    def process_chunk(self, max_duration=120, target_sample_rate=None):
        """
        Process a chunk of the file (memory efficient)
        
        Parameters:
        -----------
        max_duration : float
            Maximum seconds to process (default 120)
        target_sample_rate : int, optional
            Downsample to this rate (default: keep original)
        
        Returns:
        --------
        channel_1, channel_2, effective_sample_rate
        """
        print(f"\n📊 Processing file chunk...")
        print(f"Processing duration: {min(max_duration, self.duration):.1f} seconds")
        
        # Calculate samples to read
        max_samples = min(
            int(max_duration * self.sample_rate),
            self.num_samples
        )
        
        print(f"Reading {max_samples:,} samples...")
        
        # Read file with memory mapping (doesn't load all into RAM)
        sample_rate, data = wavfile.read(self.filepath, mmap_mode='r')
        
        # Extract just the chunk we need
        data_chunk = data[:max_samples].copy()
        
        # Separate channels
        if self.num_channels == 2:
            channel_1 = data_chunk[:, 0].astype(np.float32)
            channel_2 = data_chunk[:, 1].astype(np.float32)
        else:
            raise ValueError("File must be stereo (2 channels)")
        
        # Normalize
        if data_chunk.dtype in [np.int16, np.int32]:
            max_val = np.iinfo(data_chunk.dtype).max
            channel_1 /= max_val
            channel_2 /= max_val
        
        # Downsample if requested
        if target_sample_rate and target_sample_rate < sample_rate:
            print(f"Downsampling from {sample_rate} Hz to {target_sample_rate} Hz...")
            
            downsample_factor = sample_rate // target_sample_rate
            channel_1 = signal.decimate(channel_1, downsample_factor, ftype='fir')
            channel_2 = signal.decimate(channel_2, downsample_factor, ftype='fir')
            effective_sample_rate = sample_rate // downsample_factor
            
            print(f"✓ New sample rate: {effective_sample_rate} Hz")
            print(f"✓ New samples per channel: {len(channel_1):,}")
        else:
            effective_sample_rate = sample_rate
        
        print(f"✓ Memory usage: ~{(channel_1.nbytes + channel_2.nbytes) / (1024*1024):.1f} MB")
        
        return channel_1, channel_2, effective_sample_rate
    
    def quick_amt_analysis(self, max_duration=120, target_sample_rate=2000, 
                          resistivity=100, target_depth=700, output_dir='amt_results_large'):
        """
        Perform quick AMT analysis on large file
        
        Parameters:
        -----------
        max_duration : float
            Seconds to process (default 120)
        target_sample_rate : int
            Downsample to this rate for speed (default 2000 Hz)
        resistivity : float
            Assumed earth resistivity (Ω·m)
        target_depth : float
            Target investigation depth (m)
        output_dir : str
            Output directory
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Load metadata first
        self.load_metadata()
        
        # Process chunk
        ch1, ch2, sr = self.process_chunk(max_duration, target_sample_rate)
        
        # Compute AMT parameters
        print(f"\n⚡ Computing AMT parameters...")
        amt_data = self._compute_amt_welch(ch1, ch2, sr, resistivity)
        
        # Create plots
        print(f"\n📊 Creating plots...")
        self._create_plots(ch1, ch2, sr, amt_data, target_depth, output_dir)
        
        # Export data
        print(f"\n💾 Exporting data...")
        self._export_data(ch1, ch2, sr, amt_data, output_dir)
        
        print(f"\n{'='*70}")
        print(f"✓ PROCESSING COMPLETE!")
        print(f"{'='*70}")
        print(f"Results saved to: {output_dir}/")
        print(f"\nFiles created:")
        print(f"  • time_series.png")
        print(f"  • amt_sounding_curve.png")
        print(f"  • investigation_depth.png")
        print(f"  • amt_parameters.csv")
        print(f"  • processing_summary.txt")
        
        return amt_data
    
    def _compute_amt_welch(self, ch1, ch2, sr, resistivity):
        """Compute AMT using Welch's method"""
        
        nperseg = min(1024, len(ch1) // 10)
        
        # Cross-spectral density
        frequencies, Pxy = signal.csd(ch1, ch2, fs=sr, nperseg=nperseg, noverlap=nperseg//2)
        
        # Auto-spectral density
        _, Pyy = signal.welch(ch2, fs=sr, nperseg=nperseg, noverlap=nperseg//2)
        
        # Impedance
        Z = Pxy / (Pyy + 1e-10)
        
        # Apparent resistivity
        mu_0 = 4 * np.pi * 1e-7
        omega = 2 * np.pi * frequencies
        apparent_resistivity = np.abs(Z)**2 / (mu_0 * omega)
        
        # Phase
        phase = np.angle(Z, deg=True)
        
        # Investigation depth
        depths = 503 * np.sqrt(resistivity / frequencies)
        
        return {
            'frequencies': frequencies,
            'apparent_resistivity': apparent_resistivity,
            'phase': phase,
            'depths': depths,
            'resistivity': resistivity
        }
    
    def _create_plots(self, ch1, ch2, sr, amt_data, target_depth, output_dir):
        """Create visualization plots"""
        
        # Time series
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        time = np.arange(len(ch1)) / sr
        
        # Downsample for plotting if needed
        if len(time) > 50000:
            step = len(time) // 50000
            time = time[::step]
            ch1_plot = ch1[::step]
            ch2_plot = ch2[::step]
        else:
            ch1_plot = ch1
            ch2_plot = ch2
        
        ax1.plot(time, ch1_plot, linewidth=0.5, color='#667eea')
        ax1.set_ylabel('Amplitude', fontsize=12)
        ax1.set_title('Channel 1 - Electric Field', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(time, ch2_plot, linewidth=0.5, color='#764ba2')
        ax2.set_xlabel('Time (seconds)', fontsize=12)
        ax2.set_ylabel('Amplitude', fontsize=12)
        ax2.set_title('Channel 2 - Magnetic Field', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/time_series.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # AMT sounding curve
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # Filter valid frequencies
        mask = (amt_data['frequencies'] >= 0.1) & (amt_data['apparent_resistivity'] > 0)
        freq = amt_data['frequencies'][mask]
        rho = amt_data['apparent_resistivity'][mask]
        phase = amt_data['phase'][mask]
        
        ax1.loglog(freq, rho, 'o-', color='#667eea', linewidth=2, markersize=4)
        ax1.set_ylabel('Apparent Resistivity (Ω·m)', fontsize=12)
        ax1.set_title('AMT Sounding Curve', fontsize=14, fontweight='bold')
        ax1.grid(True, which='both', alpha=0.3)
        ax1.invert_xaxis()
        
        ax2.semilogx(freq, phase, 'o-', color='#764ba2', linewidth=2, markersize=4)
        ax2.set_xlabel('Frequency (Hz)', fontsize=12)
        ax2.set_ylabel('Phase (degrees)', fontsize=12)
        ax2.set_ylim(-180, 180)
        ax2.grid(True, alpha=0.3)
        ax2.invert_xaxis()
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/amt_sounding_curve.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Investigation depth
        fig, ax = plt.subplots(figsize=(10, 6))
        
        depths = amt_data['depths'][mask]
        
        ax.loglog(freq, depths, 'o-', color='#28a745', linewidth=2, markersize=4)
        ax.axhline(y=target_depth, color='red', linestyle='--', linewidth=2, 
                   label=f'Target ({target_depth}m)')
        ax.set_xlabel('Frequency (Hz)', fontsize=12)
        ax.set_ylabel('Investigation Depth (m)', fontsize=12)
        ax.set_title(f'Investigation Depth (ρ = {amt_data["resistivity"]} Ω·m)', 
                     fontsize=14, fontweight='bold')
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(fontsize=10)
        ax.invert_xaxis()
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/investigation_depth.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _export_data(self, ch1, ch2, sr, amt_data, output_dir):
        """Export data to CSV and summary"""
        
        # AMT parameters
        csv_file = f'{output_dir}/amt_parameters.csv'
        header = 'Frequency(Hz),Apparent_Resistivity(Ohm-m),Phase(deg),Investigation_Depth(m)'
        
        data = np.column_stack([
            amt_data['frequencies'],
            amt_data['apparent_resistivity'],
            amt_data['phase'],
            amt_data['depths']
        ])
        
        np.savetxt(csv_file, data, delimiter=',', header=header, comments='')
        
        # Processing summary
        summary_file = f'{output_dir}/processing_summary.txt'
        
        with open(summary_file, 'w') as f:
            f.write("AMT Processing Summary\n")
            f.write("="*70 + "\n\n")
            f.write(f"File: {os.path.basename(self.filepath)}\n")
            f.write(f"File Size: {self.file_size_mb:.1f} MB\n")
            f.write(f"Processing Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("File Properties:\n")
            f.write(f"  Original Sample Rate: {self.sample_rate} Hz\n")
            f.write(f"  Channels: {self.num_channels}\n")
            f.write(f"  Total Duration: {self.duration:.2f} seconds\n")
            f.write(f"  Total Samples: {self.num_samples:,}\n\n")
            
            f.write("Processing Parameters:\n")
            f.write(f"  Processed Duration: {len(ch1) / sr:.2f} seconds\n")
            f.write(f"  Effective Sample Rate: {sr} Hz\n")
            f.write(f"  Processed Samples: {len(ch1):,}\n")
            f.write(f"  Assumed Resistivity: {amt_data['resistivity']} Ω·m\n\n")
            
            f.write("Frequency Range:\n")
            f.write(f"  Minimum: {amt_data['frequencies'][1]:.3f} Hz\n")
            f.write(f"  Maximum: {amt_data['frequencies'][-1]:.1f} Hz\n\n")
            
            f.write("Investigation Depth Range:\n")
            f.write(f"  Minimum: {amt_data['depths'][-1]:.1f} m\n")
            f.write(f"  Maximum: {amt_data['depths'][1]:.1f} m\n")


def process_large_wav(filepath, max_duration=120, target_sample_rate=2000,
                     resistivity=100, target_depth=700, output_dir=None):
    """
    Convenience function to process large WAV files
    
    Parameters:
    -----------
    filepath : str
        Path to WAV file
    max_duration : float
        Seconds to process (default 120)
    target_sample_rate : int
        Downsample to this rate (default 2000 Hz for speed)
    resistivity : float
        Earth resistivity in Ω·m (default 100)
    target_depth : float
        Target investigation depth in meters (default 700)
    output_dir : str
        Output directory (default: amt_results_FILENAME)
    
    Returns:
    --------
    amt_data : dict
        Dictionary with AMT analysis results
    """
    
    if output_dir is None:
        basename = os.path.splitext(os.path.basename(filepath))[0]
        output_dir = f'amt_results_{basename}'
    
    processor = LargeWAVProcessor(filepath)
    amt_data = processor.quick_amt_analysis(
        max_duration=max_duration,
        target_sample_rate=target_sample_rate,
        resistivity=resistivity,
        target_depth=target_depth,
        output_dir=output_dir
    )
    
    return amt_data


# Command-line interface
if __name__ == "__main__":
    import sys
    
    print("""
╔══════════════════════════════════════════════════════════════╗
║        Large WAV File Processor for AMT Analysis             ║
║              Optimized for 100+ MB files                     ║
╚══════════════════════════════════════════════════════════════╝

USAGE:
------
python large_wav_processor.py <wav_file> [options]

OPTIONS:
--------
  --duration SECONDS     Process this many seconds (default: 120)
  --sample-rate HZ       Downsample to this rate (default: 2000)
  --resistivity VALUE    Earth resistivity in Ω·m (default: 100)
  --depth METERS         Target depth in meters (default: 700)
  --output DIR           Output directory (default: auto)

EXAMPLES:
---------
# Basic usage (defaults)
python large_wav_processor.py my_large_file.wav

# Custom parameters
python large_wav_processor.py survey.wav --duration 60 --resistivity 50

# High quality (slower)
python large_wav_processor.py data.wav --duration 120 --sample-rate 5000

WHAT IT DOES:
-------------
✓ Processes large files without loading all into memory
✓ Automatically downsamples for fast processing
✓ Creates AMT sounding curves
✓ Exports CSV data for Zonge software
✓ Generates investigation depth plots
✓ Saves processing summary

TIPS:
-----
• For 151 MB file: Default settings work great (~30 seconds)
• For quality QC: Use --sample-rate 5000 or higher
• For quick check: Use --duration 30 for 30-second preview
    """)
    
    if len(sys.argv) < 2:
        print("❌ Error: Please provide a WAV file path")
        print("\nExample: python large_wav_processor.py my_file.wav")
        sys.exit(1)
    
    # Parse arguments
    filepath = sys.argv[1]
    
    kwargs = {
        'max_duration': 120,
        'target_sample_rate': 2000,
        'resistivity': 100,
        'target_depth': 700,
        'output_dir': None
    }
    
    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == '--duration' and i + 1 < len(sys.argv):
            kwargs['max_duration'] = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--sample-rate' and i + 1 < len(sys.argv):
            kwargs['target_sample_rate'] = int(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--resistivity' and i + 1 < len(sys.argv):
            kwargs['resistivity'] = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--depth' and i + 1 < len(sys.argv):
            kwargs['target_depth'] = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--output' and i + 1 < len(sys.argv):
            kwargs['output_dir'] = sys.argv[i + 1]
            i += 2
        else:
            i += 1
    
    # Process the file
    process_large_wav(filepath, **kwargs)
