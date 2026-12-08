# Bitcoin Temporal GNN

Research on detecting anomalies in dynamic graphs with graph neural networks, using the Bitcoin OTC and Alpha trust networks.

## Language

**Rating**:
One timestamped trust statement from a source user to a target user on Bitcoin OTC/Alpha, with a score from −10 to +10.
_Avoid_: Transaction, trade

**Edge**:
An undirected pair of users who have rated each other at least once, in either direction, placed in time at their first rating. Edges carry no rating score. This is what the model sees.
_Avoid_: Rating, transaction

**Injected anomaly**:
A synthetic edge between two users who have never rated each other, inserted into the test part of the stream. Injected anomalies are the ground truth for evaluation, because Bitcoin OTC/Alpha has no anomaly labels.
_Avoid_: Fake rating, negative sample

**Negative sample**:
A non-existent edge that the model generates for itself during training, by swapping one endpoint of a real edge, to learn what normal edges are not. Negative samples are a training device and are never used as ground truth.
_Avoid_: Injected anomaly, fake edge

**Edge anomaly**:
An edge that does not fit the evolving structure of the graph. Edge anomalies are the primary detection target.
_Avoid_: Fraud, outlier edge, anomalous rating

**Node anomaly**:
A user whose behaviour over time is anomalous. A secondary target that comes after edge anomalies.
_Avoid_: Fraudster, bad actor

**Anomaly score**:
A real number the model assigns to an edge (or node). Higher means more anomalous.

**Snapshot**:
The graph formed by one block of the edge stream. A sequence of snapshots is the discrete-time view of the dynamic graph.
_Avoid_: Time window, time step

**Edge-count snapshot**:
A snapshot cut after a fixed number of consecutive edges. Snapshots are equal in size but cover unequal spans of time.

**Time-interval snapshot**:
A snapshot cut at fixed intervals of time. Snapshots cover equal spans of time but hold unequal numbers of edges.

**Incremental snapshot**:
A snapshot that holds only the edges in its own block.

**Cumulative snapshot**:
A snapshot that holds every edge from the start of the stream up to the end of its block.

**Event stream**:
The ratings as an ordered sequence of timestamped edges, with no windowing. This is the continuous-time view of the dynamic graph.
