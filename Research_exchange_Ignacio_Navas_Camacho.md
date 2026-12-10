# Research exchange report
**03.08.2026 - 26.08.2026 - Heidelberg - Julio Saez-Rodriguez Lab**

**Ignacio Navas Camacho** PhD candidate in System Biology at University of Zurich - Tina Perica Lab

Research exchange working with **Martín Garrido Rodriguez-Córdoba**


## Motivation of the research exchange

The idea for this collaboration started through the "Benchmarking EGF signaling pathway inference using phosphoproteomics 
and kinase-substrate interactions" paper (https://doi.org/10.1038/s41467-026-69332-0). The goal was to exchange knowledge 
about the activation of the MAPK/ERK signaling pathway through EGF stimulation and for me to learn how to do dynamic 
network modelling. 

For this research exchange I would bring my most recent phosphoproteomics dataset where I combine temporal profile dynamics 
of EGF signaling in hTERT-HME1 WT cells with mutant cell lines where using prime editing technology 
I replaced regulatory S/T/Y with alanine. This way I can compare the effects of these point perturbations on the signal 
transduction dynamics. Due to technical problems I only managed to obtain this dataset at the end of my stay, and 
therefore, the work done was carried out on my temporal phosphoproteomics dataset only with the wild type cell line 
(hTERT-HME1) that was treated with EGF, insulin and a combination of both, but no mutant cell lines.

## Work and results

### Exploratory analysis of the temporal dynamics

The dataset I worked with since the beginning was the TMT-LC-MS/MS dataset on hTERT-HME1 dataset with 6 time points and 
3 stimulation conditions: EGF, insulin and a combination of EGF and insulin. The time points are a starvation control (no
stimulation) or 0 minutes stimulation, and 5 time points after treatment at 2, 5, 10, 15 and 90 minutes.

To see when each condition produced the largest amount of signal transduction I checked at what time points
most of the phosphorylated peptides were reaching its maximum abundance in comparison to the starvation control, and 
how many sites were significantly different from the control. Most of the phosphopeptides under  EGF treatment peaked 
at 5 minutes after stimulation (42% of the phosphopeptides), although there were still many phosphopeptides that did not 
reach maximum abundance until minute 10 (33%). The insulin treatment produced a softer and later response, 34% of them 
reached their peak abundance after 10 minutes and the peak for the rest of phosphopeptides was distributed evenly between 
the other time points. The co-stimulation with EGF+insulin created the strongest response and most of the phosphosites 
had their highest abundance after 10 minutes, 53% of them. 

### Implementation of hierarchical clustering

Clustering the temporal dynamics phosphopeptides define is one of my main interest. However, obtaining well separated 
clusters with well-defined profiles is very hard because the space in which the dataset lives is a  continuous space. 
For this purpose I have used Kmeans clustering with a relative high number of clusters. 

During the stay I have incorporated hierarchical clustering to group the centroids obtained with the Kmeans algorithm by 
similarity. This way it is easier to define cuts to merge clusters whose temporal dynamics are too similar to keep apart.

### Fitting sigmoid curves to temporal profiles

The temporal dynamics present in my dataset vary one from the other adopting different dynamics such as monotonic, 
biphasic, transient, sustained or non-responsive. The use of mathematical equations to describe these curves is 
challenging, being the reduced number of time points one of the main limitations. However, this number of time points is 
enough to fit sigmoid curves to the temporal dynamics. 

Some phosphopeptides whose temporal profiles are monotonic or sustained in time can be fitted with a sigmoid. Similar to
when drug concentration assays are performed, and a sigmoid is used to see at which drug concentration does the chemical 
reach half of its maximum activity, I have used time to see at what time does the phosphopeptide reach half of its 
maximum abundance (T50). For this I used the CurveCurator package from the Kuster Lab, and it did manage to give T50 that 
did order phosphorylation events in the same order as known by literature. For example ERK activation phosphorylation 
T202 must happen before active ERK puts a de-activating phosphorylation on T693 of EGFR. The activating phosphorylation
of ERK has a T50 of 4.6 minutes, while the de-activating phosphorylation of EGFR has a T50 of 5 minutes. Although these 
numbers have to be evaluated carefully, since that time resolution is not achived experimentaly, it shows the potential
of this analysis to order  phosphorylations events happening in the cells using temporal dynamics.

### Dynamic network modeling

This was the main idea behind the research exchange. Martin did manage to use my data on hTERT-HME1 WT cells to do a 
first dynamic RPCST with automatic inference of latent kinase activity. The model looks great and the code for doing so 
was shared with me, so I will be able to implement it with the dataset of the mutant cell lines once it is ready. 

This dynamic network modeling is of great help for my research and I think I will be able to do a proper implementation 
with the mutant cell lines to get a better understanding of the re-wiring mechanisms cells use to develop drug resistance.
In addition, I want to  slightly modify the modeling if possible to use more of the temporal dynamics information, as I 
believe there is great potential in it.

### Temporal dynamics of mutant cell lines

The dataset with temporal dynamics of the mutant cell lines arrived later than expected, so no network modeling could be 
done with this data. This remains for future work. However, during the stay, batch effect correction, preprocessing of 
the data and QC checks were done. The QC shows that the dataset is good and can be further used. Some more quality checks 
need to be done before applying the network modeling, but I am excited to do this soon.

## Collaboration and networking

The experience was great and I managed to talk about my project with several people from the lab. Besides Martin, the 
most valuable connection is Pablo Rodriguez-Mier, who was also involved in the paper "Benchmarking EGF signaling pathway 
inference using phosphoproteomics and kinase-substrate interactions". If I end up going to the EBI he will be a great 
contact to work on this project.


## Output

Although the initial idea on which the research exchange was designed could not be carried out (the network modeling with 
the mutant cell line data), all the necessary pillars were set. With this I will be able to do the modeling on this 
exciting dataset soon. The ultimate goal is to write a paper using the knowledge obtained during the exchange. The weight 
of the network modeling in the manuscript is still to be determined, but it is of great scientific interest.

