import { useState, useEffect } from 'react'
import './App.css'

function App() {
  const [ingredients, setIngredients] = useState({ similar: [], predict: [] })

  useEffect(() => {
    const fetchIngredients = async () => {
      const res = await fetch("http://127.0.0.1:8000/recommend/ingredients", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ positive: ["고구마"], mode: "default", topn: 5 }),
      });

      const data = await res.json();
      setIngredients(data)
    }

    fetchIngredients();
  }, [])

  return (
    <div className="result-row">
      <div className="result-card similar">
        <h3>
          유사한 재료 순위
          <span className="method-tag">(most_similar)</span>
        </h3>
        <ul className="result-list">
          {ingredients.similar.map((item, i) => (
            <li key={i} className="result-item">
              <div className="item-left">
                <span className="rank">{i + 1}</span>
                <span className="ingredient-name">{item.ingredient}</span>
              </div>
              <span className="score">{item.score}</span>
            </li>
          ))}
        </ul>
      </div>

      {/* <div className="result-card predict">
        <h3>
          어울리는 재료 순위
          <span className="method-tag">(predict_output_word)</span>
        </h3>
        <ul className="result-list">
          {ingredients.predict.map((item, i) => (
            <li key={i} className="result-item">
              <div className="item-left">
                <span className="rank">{i + 1}</span>
                <span className="ingredient-name">{item.ingredient}</span>
              </div>
              <span className="score">{item.score}</span>
            </li>
          ))}
        </ul>
      </div> */}
    </div>
  )
}

export default App
