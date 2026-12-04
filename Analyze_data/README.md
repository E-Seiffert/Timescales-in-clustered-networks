## Analyzing timescales in calcium recordings of patterned cultures

Code for the data analysis (Figure 3) of

> E. Seiffert, A. M. Houben, J. Soriano, A. Levina. *Connectivity motifs shape
> single-neuron timescales independently of spatial locality.

`PanelAB.py` creates visualizations of the data (layout and raster) and computes and stores the average single-neuron and global autocorrelation. 

- <analyze_Ctrl> imports data of flat culture

- <analyze_Tracks> imports data from cultures with 2 different elevations (top and bottom)

- <get_autocorrelation> computes single-neuron autocorrelations and average single-neuron autocorrelation

- <get_global_autocorrelation> computes autocorrelation of the population activity

Running the analysis is not neccecary to redraw the rest of the figure, all 4 average single-neuron and global autocorrelations are stored in `results/`and can be plotted using:

`PanelCDE` imports the autocorrelations for 8 datasets (4 patterned, 4 flat cultures), computes and plots the effective timescales of each autocorreltion (excluding A(0), setting negative values to 0 and excluding the resurrections from consecutive periodic bursts by integrating only up to 4s) and creates a summary plot of all autocorrelations.

- <get_tau> computes the effective timescale by integrating (upper sum) the autocorrealtion function up to 4s (to exclude resurrections from consecutive bursts), setting negative values to 0
