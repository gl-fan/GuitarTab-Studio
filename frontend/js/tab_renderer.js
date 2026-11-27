/**
 * SVG Guitar TAB & Chord Diagram Renderer with live playhead synchronization.
 */

const SVG_NS = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs = {}, textContent = null) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (textContent !== null) {
    el.textContent = textContent;
  }
  return el;
}

/**
 * Create a clean SVG chord fingerboard diagram (6 vertical strings, 5 frets).
 */
export function createChordDiagramSVG(diagram) {
  const width = 88;
  const height = 92;
  const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}`, width, height });

  const left = 18;
  const top = 16;
  const gridW = 54;
  const gridH = 64;
  const strGap = gridW / 5;
  const fretGap = gridH / 4;

  const baseFret = diagram.base_fret || 1;
  const frets = diagram.frets || [-1, -1, -1, -1, -1, -1];

  // Nut or base fret label
  if (baseFret <= 1) {
    svg.appendChild(
      svgEl("line", {
        x1: left,
        y1: top,
        x2: left + gridW,
        y2: top,
        stroke: "#e2e8f0",
        "stroke-width": 3.5,
      })
    );
  } else {
    svg.appendChild(
      svgEl("line", {
        x1: left,
        y1: top,
        x2: left + gridW,
        y2: top,
        stroke: "#64748b",
        "stroke-width": 1.5,
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: 4,
          y: top + fretGap * 0.7,
          fill: "#f59e0b",
          "font-size": 10,
          "font-weight": 700,
        },
        `${baseFret}fr`
      )
    );
  }

  // Horizontal fret lines
  for (let f = 1; f <= 4; f++) {
    svg.appendChild(
      svgEl("line", {
        x1: left,
        y1: top + f * fretGap,
        x2: left + gridW,
        y2: top + f * fretGap,
        stroke: "#475569",
        "stroke-width": 1,
      })
    );
  }

  // Vertical string lines (6 -> 1)
  for (let s = 0; s < 6; s++) {
    const x = left + s * strGap;
    svg.appendChild(
      svgEl("line", {
        x1: x,
        y1: top,
        x2: x,
        y2: top + gridH,
        stroke: "#64748b",
        "stroke-width": 1.4 - s * 0.12,
      })
    );
  }

  // Markers for each string
  for (let s = 0; s < 6; s++) {
    const x = left + s * strGap;
    const f = frets[s];
    if (f < 0) {
      svg.appendChild(
        svgEl(
          "text",
          {
            x,
            y: top - 5,
            "text-anchor": "middle",
            fill: "#94a3b8",
            "font-size": 10,
            "font-weight": 700,
          },
          "×"
        )
      );
    } else if (f === 0) {
      svg.appendChild(
        svgEl("circle", {
          cx: x,
          cy: top - 7,
          r: 3.3,
          fill: "none",
          stroke: "#34d399",
          "stroke-width": 1.4,
        })
      );
    } else {
      const rel = f - baseFret + 1;
      if (rel >= 1 && rel <= 4) {
        const y = top + (rel - 0.5) * fretGap;
        svg.appendChild(
          svgEl("circle", {
            cx: x,
            cy: y,
            r: 4.6,
            fill: "#38bdf8",
          })
        );
      }
    }
  }

  return svg;
}

export class TabRenderer {
  constructor(containerEl, { onSeek, onNoteClick }) {
    this.container = containerEl;
    this.onSeek = onSeek;
    this.onNoteClick = onNoteClick;

    this.result = null;
    this.measureLayouts = []; // [{ measure, rowEl, svg, x, width, playheadEl }]
    this.noteElements = new Map(); // note.id -> SVGGElement
    this.activePlayhead = null;
    this.activeNoteIds = new Set();
    this.lastScrolledRow = null;
  }

  render(result) {
    this.result = result;
    this.container.innerHTML = "";
    this.measureLayouts = [];
    this.noteElements.clear();
    this.activePlayhead = null;
    this.activeNoteIds.clear();
    this.lastScrolledRow = null;

    if (!result || !result.measures || result.measures.length === 0) {
      this.container.innerHTML = '<div class="muted" style="padding:20px">暂无可显示的乐谱小节</div>';
      return;
    }

    const measures = result.measures;
    const measuresPerRow = 4;
    const leftMargin = 46;
    const rightMargin = 16;
    const measureWidth = 290;
    const topY = 44; // Space for measure number & chord labels
    const stringGap = 18;
    const staffHeight = stringGap * 5;
    const svgHeight = topY + staffHeight + 24;

    // Group notes and chords by measure
    const notesByM = new Map();
    for (const n of result.notes || []) {
      if (!notesByM.has(n.measure)) notesByM.set(n.measure, []);
      notesByM.get(n.measure).push(n);
    }
    const chordsByM = new Map();
    for (const c of result.chords || []) {
      if (!chordsByM.has(c.measure)) chordsByM.set(c.measure, []);
      chordsByM.get(c.measure).push(c);
    }

    // Labels from string 1 (top / high e) to string 6 (bottom / low E)
    const strLabels = [...(result.tuning_labels || ["E", "A", "D", "G", "B", "e"])].reverse();

    for (let rowStart = 0; rowStart < measures.length; rowStart += measuresPerRow) {
      const chunk = measures.slice(rowStart, rowStart + measuresPerRow);
      const totalWidth = leftMargin + chunk.length * measureWidth + rightMargin;

      const rowDiv = document.createElement("div");
      rowDiv.className = "tab-system-row";

      const svg = svgEl("svg", {
        viewBox: `0 0 ${totalWidth} ${svgHeight}`,
        width: totalWidth,
        height: svgHeight,
      });

      // Draw 6 horizontal guitar strings across the system row
      for (let s = 0; s < 6; s++) {
        const y = topY + s * stringGap;
        svg.appendChild(
          svgEl(
            "text",
            {
              x: 20,
              y: y + 4,
              "text-anchor": "middle",
              fill: "#94a3b8",
              "font-size": 12,
              "font-family": "var(--font-mono)",
              "font-weight": 700,
            },
            strLabels[s] || ""
          )
        );
        svg.appendChild(
          svgEl("line", {
            x1: leftMargin,
            y1: y,
            x2: leftMargin + chunk.length * measureWidth,
            y2: y,
            stroke: "#334155",
            "stroke-width": 1 + s * 0.14,
          })
        );
      }

      // Left double bar on first line
      svg.appendChild(
        svgEl("line", {
          x1: leftMargin,
          y1: topY,
          x2: leftMargin,
          y2: topY + staffHeight,
          stroke: "#64748b",
          "stroke-width": 2.2,
        })
      );

      // Playhead line for this row (hidden until active)
      const playhead = svgEl("line", {
        x1: leftMargin,
        y1: topY - 14,
        x2: leftMargin,
        y2: topY + staffHeight + 10,
        stroke: "#ef4444",
        "stroke-width": 2.2,
        opacity: 0,
      });

      // Draw each measure in this row
      chunk.forEach((m, idx) => {
        const mx = leftMargin + idx * measureWidth;
        const mEndX = mx + measureWidth;

        // Clickable measure background for instant seek
        const hitRect = svgEl("rect", {
          x: mx,
          y: topY - 12,
          width: measureWidth,
          height: staffHeight + 24,
          fill: "transparent",
          class: "tab-measure-hit",
        });
        hitRect.addEventListener("click", (evt) => {
          const rect = svg.getBoundingClientRect();
          const scaleX = totalWidth / rect.width;
          const clickX = (evt.clientX - rect.left) * scaleX;
          const frac = Math.max(0, Math.min(0.99, (clickX - mx) / measureWidth));
          const seekTime = m.start + frac * (m.end - m.start);
          this.onSeek?.(seekTime);
        });
        svg.appendChild(hitRect);

        // Beat gridlines (subtle dashed)
        for (let b = 1; b < m.beats; b++) {
          const bx = mx + (b / m.beats) * measureWidth;
          svg.appendChild(
            svgEl("line", {
              x1: bx,
              y1: topY,
              x2: bx,
              y2: topY + staffHeight,
              stroke: "#1e293b",
              "stroke-width": 1,
              "stroke-dasharray": "3,3",
            })
          );
        }

        // Measure barline at right edge
        svg.appendChild(
          svgEl("line", {
            x1: mEndX,
            y1: topY,
            x2: mEndX,
            y2: topY + staffHeight,
            stroke: "#64748b",
            "stroke-width": 1.6,
          })
        );

        // Measure number
        svg.appendChild(
          svgEl(
            "text",
            {
              x: mx + 5,
              y: 15,
              fill: "#64748b",
              "font-size": 10.5,
              "font-family": "var(--font-mono)",
            },
            `M${m.number}`
          )
        );

        // Chords above this measure
        const mChords = chordsByM.get(m.number) || [];
        for (const ch of mChords) {
          const cx = mx + 12 + (ch.beat / m.beats) * (measureWidth - 24);
          const label = result.capo > 0 ? ch.shape : ch.chord;
          svg.appendChild(
            svgEl(
              "text",
              {
                x: cx,
                y: 30,
                fill: "#fbbf24",
                "font-size": 14,
                "font-weight": 700,
              },
              label
            )
          );
        }

        // Notes on strings
        const mNotes = notesByM.get(m.number) || [];
        const stepsPerMeasure = m.beats * 4;
        for (const n of mNotes) {
          const frac = Math.min(0.95, (n.grid_step + 0.45) / stepsPerMeasure);
          const nx = mx + 12 + frac * (measureWidth - 22);
          const ny = topY + (n.string - 1) * stringGap;

          const g = svgEl("g", { class: "tab-note-group" });
          const fretStr = String(n.fret);
          const boxW = fretStr.length > 1 ? 20 : 15;

          g.appendChild(
            svgEl("rect", {
              x: nx - boxW / 2,
              y: ny - 8,
              width: boxW,
              height: 16,
              rx: 4,
              fill: "#162235",
              stroke: "#38bdf8",
              "stroke-width": 1,
            })
          );
          g.appendChild(
            svgEl(
              "text",
              {
                x: nx,
                y: ny + 4,
                "text-anchor": "middle",
                fill: "#f1f5f9",
                "font-size": 11.5,
                "font-family": "var(--font-mono)",
                "font-weight": 700,
              },
              fretStr
            )
          );

          g.addEventListener("click", (evt) => {
            evt.stopPropagation();
            this.onNoteClick?.(n);
          });

          svg.appendChild(g);
          this.noteElements.set(n.id, g);
        }

        this.measureLayouts.push({
          measure: m,
          rowEl: rowDiv,
          x: mx,
          width: measureWidth,
          playheadEl: playhead,
        });
      });

      svg.appendChild(playhead);
      rowDiv.appendChild(svg);
      this.container.appendChild(rowDiv);
    }
  }

  updatePlayhead(timeSec, autoScroll = true) {
    if (!this.result) return;

    // Hide previous playhead if moving rows
    let currentLayout = null;
    for (let i = 0; i < this.measureLayouts.length; i++) {
      const lay = this.measureLayouts[i];
      if (timeSec >= lay.measure.start && timeSec < lay.measure.end) {
        currentLayout = lay;
        break;
      }
    }

    if (this.activePlayhead && (!currentLayout || currentLayout.playheadEl !== this.activePlayhead)) {
      this.activePlayhead.setAttribute("opacity", "0");
    }

    if (currentLayout) {
      const m = currentLayout.measure;
      const frac = Math.max(0, Math.min(1, (timeSec - m.start) / Math.max(0.05, m.end - m.start)));
      const px = currentLayout.x + frac * currentLayout.width;
      currentLayout.playheadEl.setAttribute("x1", String(px));
      currentLayout.playheadEl.setAttribute("x2", String(px));
      currentLayout.playheadEl.setAttribute("opacity", "1");
      this.activePlayhead = currentLayout.playheadEl;

      if (autoScroll && this.lastScrolledRow !== currentLayout.rowEl) {
        this.lastScrolledRow = currentLayout.rowEl;
        currentLayout.rowEl.scrollIntoView({ behavior: "smooth", block: "center" });
      }
    }

    // Highlight active notes
    const nextActive = new Set();
    for (const n of this.result.notes || []) {
      if (timeSec >= n.start - 0.04 && timeSec <= Math.max(n.end, n.start + 0.16)) {
        nextActive.add(n.id);
      }
    }

    for (const oldId of this.activeNoteIds) {
      if (!nextActive.has(oldId)) {
        this.noteElements.get(oldId)?.classList.remove("active-note");
      }
    }
    for (const newId of nextActive) {
      if (!this.activeNoteIds.has(newId)) {
        this.noteElements.get(newId)?.classList.add("active-note");
      }
    }
    this.activeNoteIds = nextActive;

    return currentLayout ? currentLayout.measure.number : null;
  }
}
