import urllib.request
import os
import math
from Bio.PDB import *
from Bio.PDB.MMCIFParser import MMCIFParser
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
import numpy as np

url = "https://files.rcsb.org/download/6p8i.pdb"
filename = "6p8i.pdb"

if not os.path.isfile(filename):
    urllib.request.urlretrieve(url, filename)
    print(f"Downloaded {filename}")
else:
    print(f"{filename} already exists")

# defining the name of the file. Should be in the same folder as the program/notebook.
pdbfile = open ("6p8i.pdb")
for line in pdbfile:
    # only ATOM lines will be considered
    if line.startswith("ATOM"):
        # obtaining the atom name and getting rid of spaces
        atom=line[12:15].replace(" ","")
        # the chain identifier is 1 character
        chain=line[21:22]
        # processing only lines of CA atoms in chain A
        if atom == "CA" and chain == "A":
            # the append function adds a value to the array. The substring at given positions of the line
            # should be converted to a floating-point number.
            coordx.append(float(line[30:37]))
            coordy.append(float(line[38:45]))
            coordz.append(float(line[46:53]))
            # storing residue numbers, they are integers
            pdb_resnum.append(int(line[22:27]))
            # we have appended a value to each array, they should have equal size and the data
            # for the same residue should be accessible at the same index that corresponds to nres
            # (the first index is zero and we set nres to zero above). Now we increase nres to keep track.
            nres=nres+1

# Initialization: filling the contact matrix with zeroes
contact_matrix = [[0 for h in range(nres)] for k in range(nres)]

# filling the matrix
for x in range(nres):
    for y in range(x):
      distance = ((coordx[x] - coordx[y]) ** 2 + \
            (coordy[x] - coordy[y]) ** 2 + \
            (coordz[x] - coordz[y]) ** 2)

      distance = math.sqrt(distance)
      if distance <= cutoff:
        contact_matrix[x][y] = 1
        contact_matrix[y][x] = 1

def contacts_intradomain(p, q):
    # definition comes here for a domain starting at postion p and ending at position q.
    # The concats in the corresponding upper triangle matrix should be counted and returned.
    contacts_i = 0
    for t in range(p, q):
        for u in range(t + 1, q):
            contacts_i += contact_matrix[t][u]
    return contacts_i

def contacts_interdomain(p1, p2, q1, q2):
    # definition comes here. Contacts should be counted in a recatangular area where
    # domain A starts at p1 and ends at q1 and domain B from p2 to q2.
    contacts_e = 0
    for t in range(p1, q1):
        for u in range(p2, q2):
            contacts_e += contact_matrix[t][u]
    return contacts_e

for c in range(1, nres - 1):
    intra_A = contacts_intradomain(0, c)
    intra_B = contacts_intradomain(c, nres)
    interdomain = contacts_interdomain(0, c, c, nres)
    if interdomain != 0:
        D = (intra_A * intra_B) / (interdomain ** 2)
    else:
        D = 0
    print("%3d %5.2f" % (pdb_resnum[c], D))

# Downloading the CIF file
url_2 = "https://files.rcsb.org/download/6p8i.cif"
filename_2 = "6p8i.cif"

if not os.path.isfile(filename_2):
    urllib.request.urlretrieve(url_2, filename_2)
    print(f"Downloaded {filename_2}")
else:
    print(f"{filename_2} already exists")

# changing the parser to MMCIFParser as we have a .cif file
parser = MMCIFParser() # Changed from PDBParser
# reading in the cif file
c1r_struct = parser.get_structure("6p8i", "6p8i.cif")

# Create a list to store CA atoms from chain A
ca_atoms_chain_a = []
# Iterate through all atoms in the structure
for atom in c1r_struct.get_atoms():
    # Check if the atom is a CA atom and belongs to chain A
    if atom.get_name() == 'CA' and atom.get_parent().get_parent().get_id() == 'A':
        ca_atoms_chain_a.append(atom)

# Now iterate through the list of CA atoms and calculate distances
for i, ca1 in enumerate(ca_atoms_chain_a):
    for j, ca2 in enumerate(ca_atoms_chain_a):
        # Avoid calculating the same distance twice and distance of an atom to itself
        if j < i:
            distance = ca1 - ca2
            print(f"Distance between CA of {ca1.get_parent().id[1]} and CA of {ca2.get_parent().id[1]}: {distance:.2f}")

uniprot_resnum_list = []
D_values = []

for c in range(1, nres - 1):
    intra_A = contacts_intradomain(0, c)
    intra_B = contacts_intradomain(c, nres)
    interdomain = contacts_interdomain(0, c, c, nres)
    if interdomain != 0:
        D = (intra_A * intra_B) / (interdomain ** 2)
    else:
        D = 0

    uniprot_resnum = pdb_resnum[c] + 42
    uniprot_resnum_list.append(uniprot_resnum)
    D_values.append(D)

for i in range(len(uniprot_resnum_list)):
    print("%3d %6.2f" % (uniprot_resnum_list[i], D_values[i]))

# Finding the peaks
D_arr = np.array(D_values)
res_arr = np.array(uniprot_resnum_list)
peaks_all, props = find_peaks(D_arr, prominence=0.15)
print("All peaks found:", len(peaks_all))

# Finding the major peaks by prominence
k = 4
prominences = props['prominences']
order = np.argsort(prominences)[::-1]
top_idx = order[:k] if k <= len(order) else order
selected_peaks = peaks_all[top_idx]
selected_peaks = np.sort(selected_peaks)

print("Selected top peaks (indices in arrays):", selected_peaks)
print("Selected top peaks (UniProt positions):", res_arr[selected_peaks])
for p in selected_peaks:
    print(f"Peak at UniProt {res_arr[p]}: D={D_arr[p]:.2f}, prominence={prominences[np.where(peaks_all==p)][0]:.2f}")

# Finding the domain intervals by major peaks
domains = []
start = res_arr[0]
for i, p in enumerate(selected_peaks):
    cut_pos = int(res_arr[p])
    # domain from start to cut_pos
    domains.append((start, cut_pos))
    start = cut_pos + 1
# last domain end at the last position
domains.append((start, int(res_arr[-1])))
print("Predicted domains (UniProt numbering):")
for i, dom in enumerate(domains, 1):
    print(f"Domain {i}: {dom[0]} - {dom[1]}")

# Plot the domain boundaries
plt.figure(figsize=(12,5))
plt.plot(res_arr, D_arr, lw=1.5)
plt.scatter(res_arr[peaks_all], D_arr[peaks_all], s=20, color='orange', label='All peaks')
plt.scatter(res_arr[selected_peaks], D_arr[selected_peaks], s=50, color='red', label='Selected domain boundaries')
for p in selected_peaks:
    plt.axvline(x=res_arr[p], color='red', linestyle='--', alpha=0.8)
plt.xlabel("Residue number (UniProt numbering)")
plt.ylabel("D-value")
plt.title("Domain boundary detection (6P8I) — UniProt numbering corrected (+40)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
