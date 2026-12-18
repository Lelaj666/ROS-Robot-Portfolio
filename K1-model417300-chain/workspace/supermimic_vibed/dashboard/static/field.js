import * as THREE from 'three';

/** Training half-pitch; historical full-pitch recordings keep their own geometry. */
export class FootballField {
  constructor(scene, config) {
    this.scene = scene; this.config = config;
    this.root = new THREE.Group(); this.root.name = 'football_field';
    this.surfaceRoot = new THREE.Group(); this.root.add(this.surfaceRoot);
    this.obstacleRoot = new THREE.Group(); this.root.add(this.obstacleRoot);
    this.stadiumRoot = new THREE.Group(); this.root.add(this.stadiumRoot);
    scene.add(this.root);
    this.materials = new Map();
    this.markingSegments = [];
    this.buildGround(); this.buildMarkings(); this.buildStadium();
    this.ball = new THREE.Mesh(new THREE.SphereGeometry(config.ball_radius, 48, 32),
      new THREE.MeshStandardMaterial({ map: this.ballTexture(), roughness: .72, metalness: 0 }));
    this.ball.name = 'football'; this.ball.castShadow = true; this.root.add(this.ball);
    this.shadow = new THREE.Mesh(new THREE.CircleGeometry(config.ball_radius * 1.18, 40),
      new THREE.MeshBasicMaterial({ color: '#102018', transparent: true, opacity: .35, depthWrite: false }));
    this.shadow.position.z = .006; this.root.add(this.shadow);
    this.trainingTarget = new THREE.Mesh(new THREE.TorusGeometry(.07, .008, 8, 40),
      new THREE.MeshBasicMaterial({color: '#ffd37a'}));
    this.trainingTarget.name = 'approach_stop_target'; this.trainingTarget.visible = false;
    this.root.add(this.trainingTarget);
    this.updateConfig(config);
  }

  material(color, options = {}) {
    const key = `${color}:${JSON.stringify(options)}`;
    if (!this.materials.has(key)) this.materials.set(key, new THREE.MeshStandardMaterial({ color, roughness: .86, ...options }));
    return this.materials.get(key);
  }
  box(size, pos, color, parent = this.surfaceRoot, materialOptions = {}) {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), this.material(color, materialOptions));
    mesh.position.fromArray(pos); mesh.castShadow = true; mesh.receiveShadow = true; parent.add(mesh); return mesh;
  }
  cylinder(top, bottom, height, pos, color, parent = this.surfaceRoot, materialOptions = {}) {
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(top, bottom, height, 16), this.material(color, materialOptions));
    mesh.rotation.x = Math.PI / 2; mesh.position.fromArray(pos); mesh.castShadow = true; mesh.receiveShadow = true;
    parent.add(mesh); return mesh;
  }
  beam(a, b, radius, color, parent = this.surfaceRoot, materialOptions = {}) {
    const start = new THREE.Vector3(...a), end = new THREE.Vector3(...b), delta = end.clone().sub(start);
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(radius, radius, delta.length(), 12), this.material(color, materialOptions));
    mesh.position.copy(start).add(end).multiplyScalar(.5);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), delta.normalize());
    mesh.castShadow = true; mesh.receiveShadow = true; parent.add(mesh); return mesh;
  }
  line(points, color = '#f1f1e7', parent = this.surfaceRoot, radius = .012, opacity = 1) {
    const vertices = points.map(p => new THREE.Vector3(p[0], p[1], p[2] ?? .018));
    const curve = new THREE.CatmullRomCurve3(vertices, false, 'centripetal');
    const mesh = new THREE.Mesh(new THREE.TubeGeometry(curve, Math.max(8, vertices.length * 2), radius, 5, false),
      this.material(color, { roughness: .68, transparent: opacity < 1, opacity, depthWrite: opacity >= 1 }));
    mesh.receiveShadow = true; parent.add(mesh); return mesh;
  }
  markingSegment(a, b, width = this.config.line_width || .10) {
    this.markingSegments.push([a, b, width]);
  }
  markingPath(points, width = this.config.line_width || .10) {
    for (let i = 1; i < points.length; i++) this.markingSegment(points[i - 1], points[i], width);
  }
  rectangle(x0, y0, x1, y1) {
    this.markingPath([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]);
  }
  circle(x, y, radius, z = .018) {
    this.markingPath(Array.from({ length: 161 }, (_, i) => [x + Math.cos(i / 160 * 2 * Math.PI) * radius,
      y + Math.sin(i / 160 * 2 * Math.PI) * radius]), this.config.line_width || .10);
  }
  arc(points) {
    this.markingPath(points, this.config.line_width || .10);
  }
  spot(x, y, radius = .055) {
    const mesh = new THREE.Mesh(new THREE.CircleGeometry(radius, 20), this.material('#f3f2e8', { roughness: .75 }));
    mesh.position.set(x, y, .02); mesh.receiveShadow = true; this.surfaceRoot.add(mesh);
  }
  finishMarkings() {
    const positions = [], indices = [];
    for (const [a, b, width] of this.markingSegments) {
      const dx = b[0] - a[0], dy = b[1] - a[1], length = Math.hypot(dx, dy);
      if (length < 1e-8) continue;
      const px = -dy / length * width / 2, py = dx / length * width / 2, base = positions.length / 3;
      positions.push(a[0] + px, a[1] + py, .016, b[0] + px, b[1] + py, .016,
        b[0] - px, b[1] - py, .016, a[0] - px, a[1] - py, .016);
      indices.push(base, base + 2, base + 1, base, base + 3, base + 2);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3)); geometry.setIndex(indices);
    geometry.computeVertexNormals();
    const mesh = new THREE.Mesh(geometry, this.material('#f4f3e9', { roughness: .9 }));
    mesh.receiveShadow = true; mesh.name = 'pitch_markings'; this.surfaceRoot.add(mesh);
    this.markingSegments = [];
  }

  grassTexture() {
    const canvas = document.createElement('canvas'); canvas.width = 1400; canvas.height = 900;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#2c7542'; ctx.fillRect(0, 0, canvas.width, canvas.height);
    const stripe = canvas.width / 14;
    for (let i = 0; i < 14; i++) {
      ctx.fillStyle = i % 2 ? 'rgba(12,43,23,.13)' : 'rgba(170,201,134,.055)';
      ctx.fillRect(i * stripe, 0, stripe, canvas.height);
      ctx.fillStyle = 'rgba(7,34,18,.08)'; ctx.fillRect(i * stripe + stripe - 2, 0, 2, canvas.height);
    }
    // Fine deterministic blade/noise detail keeps the turf from reading as flat polygons.
    let seed = 473921;
    const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
    for (let i = 0; i < 22000; i++) {
      const x = rand() * canvas.width, y = rand() * canvas.height;
      ctx.fillStyle = rand() > .52 ? 'rgba(183,211,142,.045)' : 'rgba(3,31,15,.055)';
      ctx.fillRect(x, y, 1, 2 + rand() * 3);
    }
    const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = 8; texture.wrapS = texture.wrapT = THREE.ClampToEdgeWrapping; return texture;
  }
  buildGround() {
    const { length, width } = this.config;
    const margin = this.config.half_field ? 3 : 8;
    const runoff = new THREE.Mesh(new THREE.PlaneGeometry(length + margin, width + margin),
      this.material('#38564a', { roughness: 1 }));
    runoff.position.z = -.025; runoff.receiveShadow = true; this.surfaceRoot.add(runoff);
    const pitch = new THREE.Mesh(new THREE.PlaneGeometry(length, width),
      new THREE.MeshStandardMaterial({ map: this.grassTexture(), roughness: 1, metalness: 0 }));
    pitch.name = 'pitch_ground'; pitch.position.z = 0; pitch.receiveShadow = true; this.surfaceRoot.add(pitch);
    this.box([length + margin, width + margin, .12], [0, 0, -.105], '#253a31');
  }
  buildMarkings() {
    const c = this.config, l = c.length, w = c.width, hl = l / 2, hw = w / 2;
    const line = c.line_width || .10;
    // Keep every painted marking inside the field: the outside edge is the boundary.
    this.markingPath([[-hl + line / 2, -hw + line / 2], [hl - line / 2, -hw + line / 2],
      [hl - line / 2, hw - line / 2], [-hl + line / 2, hw - line / 2], [-hl + line / 2, -hw + line / 2]], line);
    if (c.half_field) {
      // The rear edge is the halfway line; only the attacking half remains.
      const radius = c.center_circle_radius || 1.2;
      this.arc(Array.from({ length: 81 }, (_, i) => {
        const angle = -Math.PI / 2 + i / 80 * Math.PI;
        return [-hl + radius * Math.cos(angle), radius * Math.sin(angle)];
      }));
      this.spot(-hl + line / 2, 0, line / 2);
    } else {
      this.markingSegment([0, -hw], [0, hw], line);
      this.circle(0, 0, c.center_circle_radius || 9.15); this.spot(0, 0, .09);
    }
    for (const side of c.half_field ? [1] : [-1, 1]) {
      const x = side * hl;
      const box = c.penalty_area_depth || 16.5, boxHalf = (c.penalty_area_width || 40.32) / 2;
      const goalBox = c.goal_area_depth || 5.5, goalBoxHalf = (c.goal_area_width || 18.32) / 2;
      const penaltyX = side * (hl - (c.penalty_spot_distance || 11));
      this.rectangle(side > 0 ? x - box : x, -boxHalf, side > 0 ? x : x + box, boxHalf);
      this.rectangle(side > 0 ? x - goalBox : x, -goalBoxHalf, side > 0 ? x : x + goalBox, goalBoxHalf);
      this.spot(penaltyX, 0, .09);
      const arcRadius = c.penalty_arc_radius || 9.15;
      const arcHalfAngle = Math.acos(Math.min(1, Math.max(0, (box - (c.penalty_spot_distance || 11)) / arcRadius)));
      const arcCenter = side > 0 ? Math.PI : 0;
      this.arc(Array.from({ length: 65 }, (_, i) => {
        const angle = arcCenter - arcHalfAngle + (2 * arcHalfAngle * i / 64);
        return [penaltyX + arcRadius * Math.cos(angle), arcRadius * Math.sin(angle)];
      }));
      this.goal(side);
      // Law 1 corner arcs and 1.5 m corner flags.
      for (const ySide of [-1, 1]) {
        const angleStart = side > 0 ? (ySide > 0 ? Math.PI : Math.PI / 2) : (ySide > 0 ? Math.PI * 1.5 : 0);
        const radius = c.corner_arc_radius || 1;
        this.arc(Array.from({ length: 25 }, (_, i) => {
          const a = angleStart + i / 24 * Math.PI / 2;
          return [x + radius * Math.cos(a), ySide * hw + radius * Math.sin(a)];
        }));
        const flagHeight = c.flag_height || 1.5;
        this.cylinder(.014, .014, flagHeight, [x, ySide * hw, flagHeight / 2], '#e9eee5');
        const flag = new THREE.Mesh(new THREE.BufferGeometry(), this.material(ySide < 0 ? '#e54f45' : '#f4c84a', { side: THREE.DoubleSide }));
        const shape = new THREE.Shape(); shape.moveTo(0, 0); shape.lineTo(.25, -.08); shape.lineTo(0, -.18); shape.closePath();
        flag.geometry = new THREE.ShapeGeometry(shape); flag.scale.set(2, 2, 2);
        flag.position.set(x, ySide * hw, flagHeight - .03); flag.rotation.y = Math.PI / 2; this.surfaceRoot.add(flag);
      }
    }
    this.finishMarkings();
  }
  goal(side) {
    const { length, goal_width: width, goal_height: height, goal_depth: depth } = this.config;
    const x = side * length / 2, half = width / 2, back = x + side * depth;
    const frame = '#f5f4ec';
    const postOffset = this.config.post_radius || .06, postHeight = height + postOffset;
    for (const y of [-half - postOffset, half + postOffset]) {
      this.beam([x, y, .025], [x, y, postHeight], postOffset, frame);
    }
    this.beam([x, -half - postOffset, postHeight], [x, half + postOffset, postHeight], postOffset, frame);
    for (const y of [-half - postOffset, half + postOffset]) {
      this.beam([x, y, .025], [back, y, .025], .025, '#d6e0d8');
      this.beam([x, y, postHeight], [back, y, .025], .022, '#d6e0d8');
    }
    // Batch a readable square net into one GPU draw call per goal.
    const netSegments = [];
    for (let y = -half; y <= half + .001; y += .24) netSegments.push([[back, y, .03], [back, y, height - .025]]);
    for (let z = .1; z < height; z += .24) netSegments.push([[back, -half, z], [back, half, z]]);
    for (const y of [-half, half]) {
      for (let d = 0; d <= depth + .001; d += .24) {
        const netTop = height * (1 - d / depth);
        netSegments.push([[x + side * d, y, .03], [x + side * d, y, netTop]]);
      }
    }
    for (let y = -half; y <= half + .001; y += .24) netSegments.push([[x, y, postHeight], [back, y, .03]]);
    const netGeometry = new THREE.BufferGeometry();
    netGeometry.setAttribute('position', new THREE.Float32BufferAttribute(netSegments.flat(3), 3));
    const netMesh = new THREE.LineSegments(netGeometry,
      new THREE.LineBasicMaterial({ color: '#dce8df', transparent: true, opacity: .48, depthWrite: false }));
    netMesh.name = `goal_${side}_net`; this.surfaceRoot.add(netMesh);
  }
  buildStadium() {
    // Keep the compact training area clear and inexpensive to render.
    if (this.config.half_field) return;
    const { length, width } = this.config;
    // Low perimeter boards with alternating club-colour panels.
    const ads = ['#f2eee1', '#d94f42', '#e8c754', '#3b89a1', '#edf0e8', '#4d9b65'];
    const z = .38, boardH = .55;
    for (const side of [-1, 1]) {
      const y = side * (width / 2 + 2.5);
      this.box([length + 5.2, .12, boardH], [0, y, z], '#e7e8df');
      for (let x = -length / 2 - 2.6; x < length / 2 + 2.6; x += 1.05) {
        this.box([.98, .025, .31], [x + .5, y - side * .071, z], ads[Math.floor((x + length / 2 + 3) / 1.05) % ads.length]);
      }
    }
    for (const side of [-1, 1]) {
      const x = side * (length / 2 + 2.5);
      this.box([.12, width + 5.2, boardH], [x, 0, z], '#e7e8df');
      for (let y = -width / 2 - 2.6; y < width / 2 + 2.6; y += 1.0) {
        this.box([.025, .92, .31], [x - side * .071, y + .45, z], ads[(Math.floor((y + width / 2 + 2) / 1.0) + 2) % ads.length]);
      }
    }
    // Compact community-ground stands: stepped concrete tiers and individual seats.
    const seatColors = ['#1d4f63', '#285d6c', '#376c76', '#deded4', '#a24840'];
    const seatColor = (position, row, positive) => {
      const section = Math.floor((position + length / 2) / 3.5);
      if (row === 2 && section === 2) return seatColors[3];
      if ((section === 0 || section === 4) && row === 1) return seatColors[4];
      return seatColors[(row + (positive ? 1 : 0)) % 3];
    };
    for (const side of [-1, 1]) {
      const outerY = side * (width / 2 + 4.1);
      this.box([length + 1.8, 2.45, .24], [0, outerY, .32], '#777f7b', this.stadiumRoot);
      for (let row = 0; row < 4; row++) {
        const y = side * (width / 2 + 3.05 + row * .48), h = .25 + row * .03, zz = .55 + row * .31;
        for (let x = -length / 2; x < length / 2; x += 3.5) {
          this.box([3.18, .34, h], [x + 1.72, y, zz], seatColor(x, row, side > 0), this.stadiumRoot);
        }
      }
      // Roof lip and slim supports make the touchline stand read as a small stadium.
      this.box([length + 2.2, .24, .12], [0, side * (width / 2 + 5.3), 2.05], '#34464a', this.stadiumRoot);
      for (const x of [-length / 2 - .65, length / 2 + .65]) this.beam([x, side * (width / 2 + 5.1), .55], [x, side * (width / 2 + 5.2), 2.02], .045, '#475b5d', this.stadiumRoot);
    }
    for (const side of [-1, 1]) {
      const outerX = side * (length / 2 + 4.1);
      this.box([2.45, width + 1.8, .24], [outerX, 0, .32], '#777f7b', this.stadiumRoot);
      for (let row = 0; row < 3; row++) {
        const x = side * (length / 2 + 3.05 + row * .48), h = .25 + row * .03, zz = .55 + row * .31;
        for (let y = -width / 2 - .4; y <= width / 2 + .4; y += .5) {
          this.box([.34, .36, h], [x, y, zz], seatColor(y, row, side > 0), this.stadiumRoot);
        }
      }
    }
    // Four floodlight masts with a visible bank of warm lamps.
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
      const x = sx * (length / 2 + 5.25), y = sy * (width / 2 + 6.35);
      this.cylinder(.055, .075, 5.0, [x, y, 2.5], '#536267', this.stadiumRoot);
      this.beam([x, y, 4.65], [x - sx * .35, y - sy * .2, 5.05], .045, '#536267', this.stadiumRoot);
      this.box([.75, .28, .14], [x - sx * .3, y - sy * .18, 5.06], '#d6d9ca', this.stadiumRoot,
        { emissive: '#e5d9a5', emissiveIntensity: .22 });
      for (let i = 0; i < 4; i++) this.box([.11, .055, .045], [x - sx * .58 + i * .16, y - sy * .18, 5.02], '#fff2c8', this.stadiumRoot,
        { emissive: '#ffdf8b', emissiveIntensity: .65 });
    }
  }
  ballTexture() {
    const canvas = document.createElement('canvas'); canvas.width = 512; canvas.height = 256;
    const ctx = canvas.getContext('2d'); ctx.fillStyle = '#f3f2e7'; ctx.fillRect(0, 0, 512, 256);
    for (let row = 0; row < 3; row++) for (let col = 0; col < 6; col++) {
      const x = (col + (row % 2) * .5) / 6 * 512, y = (row + .5) / 3 * 256;
      ctx.beginPath();
      for (let i = 0; i < 5; i++) { const a = i / 5 * Math.PI * 2, px = x + Math.cos(a) * 21, py = y + Math.sin(a) * 22; i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }
      ctx.closePath(); ctx.fillStyle = '#202a30'; ctx.fill(); ctx.strokeStyle = '#8f978b'; ctx.lineWidth = 1.4; ctx.stroke();
    }
    const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace; texture.anisotropy = 8; return texture;
  }
  updateConfig(config) {
    const geometryKeys = ['length', 'width', 'half_field', 'goal_width', 'goal_height', 'goal_depth',
      'post_radius', 'line_width', 'penalty_area_depth', 'penalty_area_width', 'goal_area_depth',
      'goal_area_width', 'penalty_spot_distance', 'penalty_arc_radius', 'center_circle_radius',
      'corner_arc_radius', 'flag_height'];
    const rebuild = geometryKeys.some(key => this.config[key] !== config[key]);
    if (this.config.ball_radius !== config.ball_radius) {
      this.ball.geometry.dispose();
      this.ball.geometry = new THREE.SphereGeometry(config.ball_radius, 48, 32);
      this.shadow.geometry.dispose();
      this.shadow.geometry = new THREE.CircleGeometry(config.ball_radius * 1.18, 40);
    }
    this.config = config;
    if (rebuild) {
      for (const group of [this.surfaceRoot, this.stadiumRoot]) {
        group.traverse(node => {
          node.geometry?.dispose();
          if (node.material?.map) node.material.map.dispose();
        });
        group.clear();
      }
      this.buildGround(); this.buildMarkings(); this.buildStadium();
    }
    for (const child of [...this.obstacleRoot.children]) {
      child.traverse(node => node.geometry?.dispose()); this.obstacleRoot.remove(child);
    }
    for (const item of config.obstacles) {
      if (item.kind === 'cone') {
        this.cylinder(.055, .13, .4, [item.x, item.y, .2], '#ee843f', this.obstacleRoot);
        this.cylinder(.11, .12, .055, [item.x, item.y, .24], '#f5ebd5', this.obstacleRoot);
        this.box([.30, .30, .025], [item.x, item.y, .0125], '#bc6f36', this.obstacleRoot);
      } else {
        this.box(item.size, [item.x, item.y, item.size[2] / 2], '#536e78', this.obstacleRoot);
        this.box([item.size[0] + .006, item.size[1], .06], [item.x, item.y, .32], '#e6bf6f', this.obstacleRoot);
      }
    }
    this.setBallPose([config.ball_x, config.ball_y, config.ball_radius + .005, 0, 0, 0, 1]);
  }
  setBallPose(pose) {
    this.ball.position.fromArray(pose); this.ball.quaternion.set(pose[3], pose[4], pose[5], pose[6]);
    this.shadow.position.x = pose[0]; this.shadow.position.y = pose[1];
  }
  setTrainingTarget(position) {
    this.trainingTarget.visible = Boolean(position);
    if (position) this.trainingTarget.position.set(position[0], position[1], .025);
  }
}
