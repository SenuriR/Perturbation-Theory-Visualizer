import { useState, useEffect, useRef } from "react"
import Plotly from "plotly.js-dist-min"
import { Matrix, EigenvalueDecomposition } from "ml-matrix"
import { BlockMath } from "react-katex"
import "katex/dist/katex.min.css"

function App() {

  const plotRef = useRef(null)

  const [lambda, setLambda] = useState(0)
  const [nLevel, setNLevel] = useState(2)

  const basisSize = 14
  const levelsToShow = 6
  const lambdaSteps = 60

  const [lambdas, setLambdas] = useState([])
  const [spectra, setSpectra] = useState([])
  const [x4diag, setX4diag] = useState([])

  useEffect(() => {
    computeCurves()
  }, [])

  useEffect(() => {
    updatePlot()
  }, [lambda, lambdas, spectra])

  function createLadderOperators(N) {

    const a = Matrix.zeros(N, N)

    for (let n = 1; n < N; n++) {
      a.set(n - 1, n, Math.sqrt(n))
    }

    const adag = a.transpose()

    return { a, adag }
  }

  function computeHamiltonian(lambdaVal) {

    const N = basisSize

    const H0 = Matrix.zeros(N, N)

    for (let n = 0; n < N; n++) {
      H0.set(n, n, n + 0.5)
    }

    const { a, adag } = createLadderOperators(N)

    const x = adag.clone().add(a).mul(1 / Math.sqrt(2))
    const x2 = x.mmul(x)
    const x4 = x2.mmul(x2)

    return { H: H0.clone().add(x4.clone().mul(lambdaVal)), x4 }
  }

  function computeCurves() {

    const lambdaVals = []
    const spectraVals = []

    const { x4 } = computeHamiltonian(0)

    const diag = []

    for (let i = 0; i < levelsToShow; i++) {
      diag.push(x4.get(i, i))
    }

    setX4diag(diag)

    for (let i = 0; i < lambdaSteps; i++) {

      const lambda = i / (lambdaSteps - 1)

      lambdaVals.push(lambda)

      const { H } = computeHamiltonian(lambda)

      const eig = new EigenvalueDecomposition(H)

      const values = eig.realEigenvalues.sort((a, b) => a - b)

      spectraVals.push(values.slice(0, levelsToShow))
    }

    setLambdas(lambdaVals)
    setSpectra(spectraVals)
  }

  function updatePlot() {

    if (spectra.length === 0) return

    const traces = []

    const colors = [
      "#2B6CFF",
      "#5A8CFF",
      "#88A9FF",
      "#AFC4FF",
      "#C9D7FF",
      "#DDE5FF"
    ]

    for (let level = 0; level < levelsToShow; level++) {

      const energies = spectra.map(row => row[level])

      traces.push({
        x: lambdas,
        y: energies,
        mode: "lines",
        line: { width: 2, color: colors[level] },
        name: `n=${level}`
      })
    }

    const currentEnergies =
      spectra[Math.floor(lambda * (lambdaSteps - 1))]

    traces.push({
      x: Array(levelsToShow).fill(lambda),
      y: currentEnergies,
      mode: "markers",
      marker: {
        size: 10,
        color: "#2B6CFF",
        line: { color: "white", width: 1 }
      },
      name: "Current Energies"
    })

    Plotly.react(
      plotRef.current,
      traces,
      {
        height: 450,
        paper_bgcolor: "white",
        plot_bgcolor: "white",

        margin: { t: 20, r: 20, l: 50, b: 50 },

        xaxis: {
          title: "Perturbation Strength λ",
          gridcolor: "#eeeeee",
          zeroline: false
        },

        yaxis: {
          title: "Energy",
          gridcolor: "#eeeeee",
          zeroline: false
        },

        legend: {
          bgcolor: "rgba(0,0,0,0)"
        }
      },
      { responsive: true }
    )
  }

  const nExample = nLevel

  const E0 = nExample + 0.5
  const expectation = x4diag[nExample] || 0
  const prediction = E0 + lambda * expectation

  const exact =
    spectra[Math.floor(lambda * (lambdaSteps - 1))]?.[nExample] || 0

  return (

    <div className="container">

      <section className="hero">

        <h1 style={{ color: "#2B6CFF" }}>Perturbation Theory Visualizer</h1>

        <p className="tagline">
          Interactive exploration of quantum perturbation theory using the anharmonic oscillator.
        </p>

      </section>

      <section className="work-section">

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1.4fr",
            gap: "40px"
          }}
        >

          {/* THEORY CARD */}

          <div className="card">

            <h3 style={{ color: "#2B6CFF" }}>Live Theory</h3>

            <div style={{ marginTop: 15, marginBottom: 25 }}>

              <label style={{ marginRight: 10 }}>Energy level n:</label>

              <input
                type="number"
                min="0"
                max={levelsToShow - 1}
                value={nLevel}
                onChange={(e) => setNLevel(parseInt(e.target.value))}
                style={{
                  width: 60,
                  padding: 6,
                  borderRadius: 6,
                  border: "1px solid #eee"
                }}
              />

            </div>

            <BlockMath math={`H(\\lambda) = H_0 + \\lambda V`} />

            <BlockMath math={`H(${lambda.toFixed(2)}) = H_0 + ${lambda.toFixed(2)}x^4`} />

            <h3 style={{ color: "#2B6CFF", marginTop: 25 }}>First Order Perturbation</h3>

            <BlockMath math={`E_n(\\lambda) \\approx E_n^{(0)} + \\lambda \\langle n|x^4|n\\rangle`} />

            <BlockMath math={`E_{${nExample}}^{(0)} = ${E0.toFixed(2)}`} />

            <BlockMath math={`\\langle ${nExample}|x^4|${nExample}\\rangle = ${expectation.toFixed(3)}`} />

            <BlockMath math={`E_{${nExample}}(${lambda.toFixed(2)}) \\approx ${prediction.toFixed(3)}`} />

            <h3 style={{ color: "#2B6CFF", marginTop: 25 }}>Exact Numerical Energy</h3>

            <BlockMath math={`E_{${nExample}}(${lambda.toFixed(2)}) = ${exact.toFixed(3)}`} />

          </div>

          {/* VISUALIZATION CARD */}

          <div className="card">

            <h3 style={{ color: "#2B6CFF" }}>Energy Spectrum</h3>

            <div
              style={{
                display: "flex",
                color: "#2B6CFF",
                alignItems: "center",
                gap: "15px",
                marginTop: "15px",
                marginBottom: "20px"
              }}
            >

              <span style={{ color: "#2B6CFF" }}>λ</span>

              <input
                type="range"
                min="0"
                max="1"
                step="0.01"
                value={lambda}
                onChange={(e) => setLambda(parseFloat(e.target.value))}
                style={{ flex: 1 }}
              />

              <span style={{ color: "#2B6CFF" }}>{lambda.toFixed(2)}</span>

            </div>

            <div
              ref={plotRef}
              style={{
                width: "100%",
                height: "450px"
              }}
            />

          </div>

        </div>

      </section>

    </div>
  )
}

export default App