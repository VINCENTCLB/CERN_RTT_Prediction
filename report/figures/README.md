# Report figures

The MLP and masked autoencoder files contain TikZ pictures for `\input` from
`report/main.tex`. Keep `\usepackage{tikz}` and `\usetikzlibrary{arrows.meta}`
in the main preamble.

```latex
\begin{figure}[t]
  \centering
  \input{figures/mlp.tex}
  \caption{Prediction path of the supervised MLP.}
  \label{fig:mlp-flow}
\end{figure}

\begin{figure*}[t]
  \centering
  \input{figures/masked_autoencoder.tex}
  \caption{Masked autoencoder pretraining and planned downstream RTT prediction. Only masked fields contribute to the reconstruction loss.}
  \label{fig:masked-ae}
\end{figure*}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/t_jepa_architecture.pdf}
  \caption{JEPA-style architecture for flow-feature representation learning.}
  \label{fig:t-jepa-architecture}
\end{figure*}
```

The T-JEPA source is a standalone LaTeX document. Recompile
`t_jepa_architecture.tex` after edits to update the PDF included in the report.
