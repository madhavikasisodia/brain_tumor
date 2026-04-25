// IMAGE PREVIEW
function previewImage(event) {
    const img = document.getElementById("preview");
    img.src = URL.createObjectURL(event.target.files[0]);
    img.style.display = "block";
}

// LOADER
function showLoader() {
    document.getElementById("loader").style.display = "block";
}

// PROGRESS BAR ANIMATION
window.onload = function() {
    let confText = "{{ confidence or 0 }}";
    if(confText){
        let value = parseFloat(confText);
        document.getElementById("progress").style.width = value + "%";
    }
}
