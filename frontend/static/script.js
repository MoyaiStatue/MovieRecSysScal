async function sendText() {
    const text = document.getElementById("textInput").value;

    const response = await fetch("/recommend/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text, top_k: 10 })
    });

    const data = await response.json();
    displayResults(data.results);
}

async function sendUser() {
    const user = document.getElementById("userInput").value;

    const response = await fetch("/recommend/user", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: parseInt(user), top_k: 10 })
    });

    const data = await response.json();
    displayResults(data.results);
}

function displayResults(results) {
    const container = document.getElementById("results");
    container.innerHTML = "";

    results.forEach(r => {
        const div = document.createElement("div");
        div.innerHTML = `<b>${r.title}</b><br>
                         ${r.genres}<br>
                         <small>Score: ${r.score.toFixed(3)}</small>`;
        container.appendChild(div);
    });
}
