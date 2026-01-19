"""
Audio Magnetotelluric (AMT) Data Processor
Processes 2-channel WAV files to image subsurface to 700m depth
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal
from scipy.fft import fft, fftfreq
import os

class AMTProcessor:
    def __init__(self, wav_file, max_depth=700, electrode_spacing=50):
        """
        Initialize AMT processor
        
        Parameters:
        -----------
        wav_file : str
            Path to 2-channel WAV file
        max_depth : float
            Maximum depth to investigate (meters)
        electrode_spacing : float
            Distance between electrodes (meters)
        """
        self.wav_file = wav_file
        self.max_depth = max_depth
        self.electrode_spacing = electrode_spacing
        self.mu0 = 4 * np.pi * 1e-7  # Magnetic permeability of free space
        
    def load_data(self):
        """Load WAV file and extract channels"""
        print(f"Loading {self.wav_file}...")
        self.sample_rate, data = wavfile.read(self.wav_file)
        
        if data.ndim != 2 or data.shape[1] != 2:
            raise ValueError("WAV file must have exactly 2 channels")
        
        # Normalize to [-1, 1] range
        if data.dtype == np.int16:
            data = data / 32768.0
        elif data.dtype == np.int32:
            data = data / 2147483648.0
        
        self.ch1 = data[:, 0]  # Typically Ex (electric field)
        self.ch2 = data[:, 1]  # Typically Hy (magnetic field)
        self.duration = len(self.ch1) / self.sample_rate
        
        print(f"Sample rate: {self.sample_rate} Hz")
        print(f"Duration: {self.duration:.2f} seconds")
        print(f"Total samples: {len(self.ch1)}")
        
    def compute_impedance(self, segment_length=8192, overlap=0.5):
        """
        Compute impedance tensor using Fourier analysis
        
        Parameters:
        -----------
        segment_length : int
            FFT window size
        overlap : float
            Overlap fraction between segments (0-1)
        """
        print("\nComputing impedance tensor...")
        
        step = int(segment_length * (1 - overlap))
        num_segments = (len(self.ch1) - segment_length) // step + 1
        
        # Storage for results
        all_frequencies = []
        all_impedances = []
        all_phases = []
        
        for i in range(num_segments):
            start = i * step
            end = start + segment_length
            
            if end > len(self.ch1):
                break
            
            # Extract segments
            ch1_seg = self.ch1[start:end]
            ch2_seg = self.ch2[start:end]
            
            # Apply Hanning window to reduce spectral leakage
            window = np.hanning(segment_length)
            ch1_seg = ch1_seg * window
            ch2_seg = ch2_seg * window
            
            # Compute FFT
            ch1_fft = fft(ch1_seg)
            ch2_fft = fft(ch2_seg)
            freqs = fftfreq(segment_length, 1/self.sample_rate)
            
            # Only use positive frequencies
            pos_freq_idx = freqs > 0
            freqs = freqs[pos_freq_idx]
            ch1_fft = ch1_fft[pos_freq_idx]
            ch2_fft = ch2_fft[pos_freq_idx]
            
            # Compute impedance Z = Ex / Hy
            # Add small epsilon to avoid division by zero
            epsilon = 1e-10
            Z = ch1_fft / (ch2_fft + epsilon)
            
            all_frequencies.extend(freqs)
            all_impedances.extend(Z)
        
        self.frequencies = np.array(all_frequencies)
        self.impedances = np.array(all_impedances)
        
        print(f"Processed {num_segments} segments")
        print(f"Frequency range: {self.frequencies.min():.2f} - {self.frequencies.max():.2f} Hz")
        
    def calculate_apparent_resistivity(self):
        """Calculate apparent resistivity and phase from impedance"""
        print("\nCalculating apparent resistivity...")
        
        # Apparent resistivity formula: ρₐ = (1/μ₀ω)|Z|²
        Z_magnitude = np.abs(self.impedances)
        omega = 2 * np.pi * self.frequencies
        
        self.apparent_resistivity = (Z_magnitude ** 2) / (self.mu0 * omega)
        
        # Phase
        self.phase = np.angle(self.impedances, deg=True)
        
        # Skin depth (penetration depth): δ = 503 * sqrt(ρₐ/f)
        self.skin_depth = 503 * np.sqrt(self.apparent_resistivity / self.frequencies)
        
        # Filter to max depth
        valid_idx = (self.skin_depth <= self.max_depth) & (self.skin_depth > 0)
        valid_idx &= (self.apparent_resistivity > 0) & np.isfinite(self.apparent_resistivity)
        valid_idx &= (self.frequencies >= 1) & (self.frequencies <= 10000)
        
        self.frequencies = self.frequencies[valid_idx]
        self.apparent_resistivity = self.apparent_resistivity[valid_idx]
        self.phase = self.phase[valid_idx]
        self.skin_depth = self.skin_depth[valid_idx]
        
        print(f"Valid data points: {len(self.frequencies)}")
        print(f"Depth range: {self.skin_depth.min():.1f} - {self.skin_depth.max():.1f} m")
        print(f"Resistivity range: {self.apparent_resistivity.min():.1f} - {self.apparent_resistivity.max():.1f} Ωm")
        
    def compute_1d_model(self, num_layers=8):
        """
        Compute simple 1D layered resistivity model
        
        Parameters:
        -----------
        num_layers : int
            Number of layers in the model
        """
        print(f"\nComputing {num_layers}-layer 1D model...")
        
        # Create depth bins
        depth_bins = np.linspace(0, self.max_depth, num_layers + 1)
        layer_depths = (depth_bins[:-1] + depth_bins[1:]) / 2
        layer_resistivities = []
        
        for i in range(num_layers):
            # Find data points in this depth range
            in_layer = (self.skin_depth >= depth_bins[i]) & (self.skin_depth < depth_bins[i+1])
            
            if np.sum(in_layer) > 0:
                # Average resistivity in this layer (geometric mean for log-distributed data)
                layer_rho = np.exp(np.mean(np.log(self.apparent_resistivity[in_layer])))
            else:
                # If no data, interpolate
                layer_rho = 100  # Default value
            
            layer_resistivities.append(layer_rho)
        
        self.model_depths = layer_depths
        self.model_resistivities = np.array(layer_resistivities)
        
        print("1D Model layers:")
        for depth, rho in zip(self.model_depths, self.model_resistivities):
            print(f"  {depth:.1f}m: {rho:.1f} Ωm")
    
    def plot_results(self, save_fig=True):
        """Generate comprehensive plots of results"""
        print("\nGenerating plots...")
        
        fig = plt.figure(figsize=(16, 10))
        
        # 1. Time series (first 1000 samples)
        ax1 = plt.subplot(3, 3, 1)
        samples_to_plot = min(1000, len(self.ch1))
        time = np.arange(samples_to_plot) / self.sample_rate
        ax1.plot(time, self.ch1[:samples_to_plot], 'b-', alpha=0.7, label='Channel 1 (Ex)')
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Amplitude')
        ax1.set_title('Time Series - Channel 1')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        ax2 = plt.subplot(3, 3, 2)
        ax2.plot(time, self.ch2[:samples_to_plot], 'r-', alpha=0.7, label='Channel 2 (Hy)')
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Amplitude')
        ax2.set_title('Time Series - Channel 2')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # 2. Apparent Resistivity vs Frequency (log-log)
        ax3 = plt.subplot(3, 3, 3)
        ax3.loglog(self.frequencies, self.apparent_resistivity, 'g.', alpha=0.5, markersize=3)
        ax3.set_xlabel('Frequency (Hz)')
        ax3.set_ylabel('Apparent Resistivity (Ωm)')
        ax3.set_title('Apparent Resistivity vs Frequency')
        ax3.grid(True, which='both', alpha=0.3)
        
        # 3. Phase vs Frequency
        ax4 = plt.subplot(3, 3, 4)
        ax4.semilogx(self.frequencies, self.phase, 'm.', alpha=0.5, markersize=3)
        ax4.set_xlabel('Frequency (Hz)')
        ax4.set_ylabel('Phase (degrees)')
        ax4.set_title('Impedance Phase vs Frequency')
        ax4.grid(True, which='both', alpha=0.3)
        ax4.axhline(45, color='k', linestyle='--', alpha=0.3, label='45° (uniform halfspace)')
        ax4.legend()
        
        # 4. Apparent Resistivity vs Depth
        ax5 = plt.subplot(3, 3, 5)
        ax5.semilogx(self.apparent_resistivity, self.skin_depth, 'b.', alpha=0.5, markersize=3)
        ax5.set_xlabel('Apparent Resistivity (Ωm)')
        ax5.set_ylabel('Depth (m)')
        ax5.set_title('Apparent Resistivity vs Depth')
        ax5.set_ylim([self.max_depth, 0])  # Invert y-axis
        ax5.grid(True, which='both', alpha=0.3)
        
        # 5. 1D Resistivity Model
        ax6 = plt.subplot(3, 3, 6)
        # Plot as step function
        for i in range(len(self.model_depths)):
            if i == 0:
                depth_top = 0
            else:
                depth_top = (self.model_depths[i-1] + self.model_depths[i]) / 2
            
            if i == len(self.model_depths) - 1:
                depth_bottom = self.max_depth
            else:
                depth_bottom = (self.model_depths[i] + self.model_depths[i+1]) / 2
            
            ax6.plot([self.model_resistivities[i], self.model_resistivities[i]], 
                    [depth_top, depth_bottom], 'r-', linewidth=2)
            if i < len(self.model_depths) - 1:
                ax6.plot([self.model_resistivities[i], self.model_resistivities[i+1]], 
                        [depth_bottom, depth_bottom], 'r-', linewidth=2)
        
        ax6.set_xlabel('Resistivity (Ωm)')
        ax6.set_ylabel('Depth (m)')
        ax6.set_title('1D Resistivity Model')
        ax6.set_ylim([self.max_depth, 0])
        ax6.set_xscale('log')
        ax6.grid(True, which='both', alpha=0.3)
        
        # 6. Penetration Depth vs Frequency
        ax7 = plt.subplot(3, 3, 7)
        ax7.loglog(self.frequencies, self.skin_depth, 'c.', alpha=0.5, markersize=3)
        ax7.set_xlabel('Frequency (Hz)')
        ax7.set_ylabel('Skin Depth (m)')
        ax7.set_title('Penetration Depth vs Frequency')
        ax7.grid(True, which='both', alpha=0.3)
        ax7.axhline(self.max_depth, color='r', linestyle='--', alpha=0.5, label=f'Max depth ({self.max_depth}m)')
        ax7.legend()
        
        # 7. Impedance magnitude
        ax8 = plt.subplot(3, 3, 8)
        Z_mag = np.abs(self.impedances)
        ax8.loglog(self.frequencies, Z_mag, 'orange', marker='.', alpha=0.5, markersize=3, linestyle='')
        ax8.set_xlabel('Frequency (Hz)')
        ax8.set_ylabel('|Z| (V/A)')
        ax8.set_title('Impedance Magnitude')
        ax8.grid(True, which='both', alpha=0.3)
        
        # 8. Data statistics
        ax9 = plt.subplot(3, 3, 9)
        ax9.axis('off')
        stats_text = f"""
        DATA SUMMARY
        {'='*30}
        File: {os.path.basename(self.wav_file)}
        Sample Rate: {self.sample_rate} Hz
        Duration: {self.duration:.2f} s
        Total Samples: {len(self.ch1):,}
        
        PROCESSING RESULTS
        {'='*30}
        Valid Frequencies: {len(self.frequencies)}
        Freq Range: {self.frequencies.min():.1f}-{self.frequencies.max():.1f} Hz
        Depth Range: {self.skin_depth.min():.1f}-{self.skin_depth.max():.1f} m
        ρₐ Range: {self.apparent_resistivity.min():.1f}-{self.apparent_resistivity.max():.1f} Ωm
        
        MODEL
        {'='*30}
        Layers: {len(self.model_depths)}
        Max Depth: {self.max_depth} m
        """
        ax9.text(0.1, 0.5, stats_text, transform=ax9.transAxes, 
                fontfamily='monospace', fontsize=9, verticalalignment='center')
        
        plt.tight_layout()
        
        if save_fig:
            output_file = self.wav_file.replace('.wav', '_AMT_results.png')
            plt.savefig(output_file, dpi=300, bbox_inches='tight')
            print(f"Saved figure to: {output_file}")
        
        plt.show()
        
    def save_results(self):
        """Save processing results to text files"""
        base_name = self.wav_file.replace('.wav', '')
        
        # Save apparent resistivity data
        output_file = base_name + '_apparent_resistivity.txt'
        with open(output_file, 'w') as f:
            f.write("# AMT Processing Results\n")
            f.write(f"# File: {self.wav_file}\n")
            f.write(f"# Max Depth: {self.max_depth} m\n")
            f.write("#\n")
            f.write("# Frequency(Hz)\tApp_Resistivity(Ohm-m)\tPhase(deg)\tDepth(m)\n")
            for freq, rho, ph, depth in zip(self.frequencies, self.apparent_resistivity, 
                                            self.phase, self.skin_depth):
                f.write(f"{freq:.4f}\t{rho:.4f}\t{ph:.4f}\t{depth:.4f}\n")
        print(f"Saved apparent resistivity data to: {output_file}")
        
        # Save 1D model
        model_file = base_name + '_1D_model.txt'
        with open(model_file, 'w') as f:
            f.write("# 1D Resistivity Model\n")
            f.write(f"# File: {self.wav_file}\n")
            f.write("#\n")
            f.write("# Depth(m)\tResistivity(Ohm-m)\n")
            for depth, rho in zip(self.model_depths, self.model_resistivities):
                f.write(f"{depth:.2f}\t{rho:.4f}\n")
        print(f"Saved 1D model to: {model_file}")
        
    def process(self):
        """Run complete processing workflow"""
        self.load_data()
        self.compute_impedance()
        self.calculate_apparent_resistivity()
        self.compute_1d_model()
        self.plot_results()
        self.save_results()
        print("\nProcessing complete!")


def main():
    """Main processing function"""
    # Configuration
    WAV_FILE = "your_amt_data.wav"  # Change this to your file path
    MAX_DEPTH = 700  # meters
    ELECTRODE_SPACING = 50  # meters (if applicable)
    
    # Check if file exists
    if not os.path.exists(WAV_FILE):
        print(f"Error: File '{WAV_FILE}' not found!")
        print("\nPlease update the WAV_FILE variable with your file path.")
        return
    
    # Create processor and run
    processor = AMTProcessor(WAV_FILE, max_depth=MAX_DEPTH, 
                            electrode_spacing=ELECTRODE_SPACING)
    processor.process()


if __name__ == "__main__":
    main()
