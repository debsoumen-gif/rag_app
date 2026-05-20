async function ask() {
    const question = document.getElementById("question").value;

    const response = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question, top_k: 5 })
    });

    const data = await response.json();
    document.getElementById("answer").textContent = data.answer || JSON.stringify(data, null, 2);
}
