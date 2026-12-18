PHASE 5 - Noisy inference
Save weights for both tasks. Rebuild the QNN with a qiskit-aer noisy V2 estimator:
1.5% two-qubit depolarizing error, 3% readout error, shots=1024. Inference only,
no retraining. FIRST prove noise is applied: on a probe circuit, show the noisy <Z>
differs from the ideal value. If they match, fix transpilation/basis gates (rzz gates
in the ZZ feature map must decompose to gates the noise model targets) before running
inference. Report clean vs noisy accuracy for binary and 4-class.

PHASE 6 - Packaging
README: architecture diagram, results table generated from results/*.json only,
figures, exact reproduce commands, and an honest limitations section (simulator only,
small MNIST subset, no quantum advantage claimed, simplistic noise model). 
