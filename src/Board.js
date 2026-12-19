class Board {
    #size;
    #resloution;
    #grid;

    #radius;

    /**
     * This class is the one that allows the 
     * user to input a number, so then it can be
     * pass to the neural network.
     * 
     * So the board is a grid of 28 by 28,
     * based on the mnist dataset images.
     */
    constructor(canvasSize) {
        this.#size = 28;
        this.#resloution = canvasSize / this.#size;
        this.#grid = new Array(this.#size * this.#size).fill(0);

        this.#radius = 2;
    }

    get board() {
        return this.#nomralizeBoard();
    }

    /**
     * This function is the main function that is called every
     * frame
     */
    update() {
        if (mouseIsPressed) {
            let mouse = this.#getMousePos();
            let x = mouse[0];
            let y = mouse[1];

            if (!this.#validCoord(x) || !this.#validCoord(y)) { return }

            this.#paint(x, y);
        }
    }

    /**
     * @returns an array with the mouse x position and y position
     */
    #getMousePos() {
        let x = Math.floor(mouseX / this.#resloution);
        let y = Math.floor(mouseY / this.#resloution);

        return [x, y];
    }

    #validCoord(value) {
        return value >= 0 && value < this.#size;
    }

    /**
     * This function simulates a brush of a radius and modify the grid
     * values, 0 if is painted, and 1 if is not
     * 
     * @param {Number} cx the mouse x coordinate
     * @param {Number} cy the mouse y coordinate
     */
    #paint(cx, cy) {
        for (let y = max(0, cy - this.#radius); y <= min(this.#size - 1, cy + this.#radius); y++) {
            for (let x = max(0, cx - this.#radius); x <= min(this.#size - 1, cx + this.#radius); x++) {

                let dx = (x - cx);
                let dy = (y - cy);

                let distance = sqrt(dx * dx + dy * dy);

                if (distance > this.#radius) continue;

                let value = 1 - (distance / this.#radius);
                let index = this.#getGridIndex(x, y);

                this.#grid[index] = max(this.#grid[index], value);
            }
        }
    }

    /**
     * Returns a copy of the board with the digits center by it mass, and the digits is contain a 20x20 box
     * 
     * @returns {Float32Array} the grid array
     */
    #nomralizeBoard() {
        const size = this.#size
        const result = new Float32Array(size * size)

        let minX = size, maxX = -1, minY = size, maxY = -1;
        let mass = 0, sumX = 0, sumY = 0;

        for (let x = 0; x < size; x++) {
            for (let y = 0; y < size; y++) {
                let value = this.#valueAt(x, y);
                if (value == 0) { continue }

                minX = Math.min(minX, x);
                maxX = Math.max(maxX, x);
                minY = Math.min(minY, y);
                maxY = Math.max(maxY, y);

                mass += value;
                sumX += x * value;
                sumY += y * value;
            }
        }

        if (mass == 0) { return result }

        const scale = 20 / Math.max(maxX - minX + 1, maxY - minY + 1);
        const massX = sumX / mass;
        const massY = sumY / mass;
        const center = (size - 1) / 2

        for (let x = 0; x < size; x++) {
            for (let y = 0; y < size; y++) {
                let srcX = massX + (x - center) / scale;
                let srcY = massY + (y - center) / scale;

                let index = this.#getGridIndex(x, y);
                result[index] = this.#sample(srcX, srcY);
            }
        }

        return result;
    }

    /**
     * Bilinear interpolation. This is needed because the coords of the new 20x20 dont always match with the grid coords
     */
    #sample(x, y) {
        let x0 = Math.floor(x), y0 = Math.floor(y);
        let fx = x - x0, fy = y - y0;

        let top = this.#valueAt(x0, y0) * (1 - fx) + this.#valueAt(x0 + 1, y0) * fx;
        let bottom = this.#valueAt(x0, y0 + 1) * (1 - fx) + this.#valueAt(x0 + 1, y0 + 1) * fx;

        return top * (1 - fy) + bottom * fy;
    }

    #valueAt(x, y) {
        if (!this.#validCoord(x) || !this.#validCoord(y)) { return 0 }
        return this.#grid[this.#getGridIndex(x, y)];
    }

    /**
     * This map the x and y coordinates to a single index value,
     * because the board information is stored in a one dim array
     * 
     * @param {Number} x 
     * @param {Number} y 
     * @returns the grid index 
     */
    #getGridIndex(x, y) {
        return Math.floor(y) * this.#size + Math.floor(x);
    }

    /**
     * Set the board to the default values
     */
    clear() {
        for (let i = 0; i < this.#grid.length; i++) {
            this.#grid[i] = 0;
        }
    }

    /**
     * It display the grid, inverting the values.
     * This is because the neural network uses white digits
     * on a black background
     */
    display() {
        for (let i = 0; i < this.#grid.length; i++) {
            let x = Math.floor(i % this.#size);
            let y = Math.floor(i / this.#size);

            let gridValue = this.#grid[i];
            fill(gridValue * 255);
            strokeWeight(0);
            rect(x * this.#resloution, y * this.#resloution, this.#resloution, this.#resloution);
        }
    }
}