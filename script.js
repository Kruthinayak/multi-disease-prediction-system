function predictDisease() {
    const age = document.getElementById("age").value;
    const bp = document.getElementById("bp").value;
    const chol = document.getElementById("chol").value;
    const sugar = document.getElementById("sugar").value;

    fetch("/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            age: age,
            bp: bp,
            chol: chol,
            sugar: sugar
        })
    })
    .then(response => response.json())
    .then(data => {
        if (data.error) {
            document.getElementById("result").innerHTML = "Error: " + data.error;
        } else {
            document.getElementById("result").innerHTML =
                "Prediction: " + data.prediction +
                "<br>Probability: " + (data.probability * 100).toFixed(2) + "%";
        }
    });
    
}
